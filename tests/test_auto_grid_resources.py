import os,unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from aks import CpuTopology,ExecutionResources,FunctionBundle,Schedule,TensorType,jit,bfloat16_dtype
from aks.topology import Cpu
from aks.block_resources import worker_cache_bytes
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.source_grid_identity import grid_execution_identity
from aks.testing import guarded_copy,guarded_empty
from test_candidate_plan_reuse import compiler
from test_auto_schedule import TARGET
from test_half_logical_selection import FUNCTIONS,reference
from aks.grid_outputs import allocate_outputs

def aligned_outputs(compiled):
    arrays={}
    result=[]
    for value in allocate_outputs(compiled):
        if id(value) not in arrays:
            storage=np.empty(value.nbytes+64,'u1')
            offset=(-int(storage.ctypes.data))%64
            arrays[id(value)]=np.ndarray(value.shape,dtype=value.dtype,buffer=storage,offset=offset)
        result.append(arrays[id(value)])
    return tuple(result)

def unmarked(a,b):
    return a@b

def unchanged(entry,args,kwargs,bound,schema, *, build=None):
    return bound,schema

class ResourceBindingTests(unittest.TestCase):
    def arrays(self):
        return (np.ones((2,65,33),'f4'),np.ones((2,17,33),'f2'),np.zeros((2,17,65),'f4'))

    def test_supplied_pool_is_discovered_once_before_selection(self):
        pool=SimpleNamespace(target=TARGET,cpus=(4,6))
        function,grid=FUNCTIONS['right']
        with jit(function,compiler=compiler(),pool=pool) as fn:
            contexts=[]
            def selected(entry,args,kwargs,bound,schema, *, build=None):
                contexts.append(entry.function.resources)
                return bound,schema
            with patch('aks.target.Target.host',side_effect=AssertionError('pool target rediscovered')), \
                 patch('aks.block_resources.worker_cache_bytes',return_value=768<<10) as cache, \
                 patch('aks.logical_tile_selection.select_binding',side_effect=selected):
                first=fn[grid]._bind_for_grid(self.arrays(),dict(precision='f16'))[2]
                self.assertEqual(cache.call_count,1)
                self.assertEqual(cache.call_args.args,((4,6),))
                self.assertEqual(fn.resources,ExecutionResources(TARGET,2,768<<10))
                self.assertIs(fn.resources,fn._logical_tile_context)
            with patch('aks.block_resources.worker_cache_bytes',side_effect=AssertionError('warm discovery')), \
                 patch('aks.logical_tile_selection.select_binding',side_effect=selected):
                again=fn[grid]._bind_for_grid(self.arrays(),dict(precision='f16'))[2]
            self.assertEqual(first,again)
            self.assertTrue(all(c is fn.resources for c in contexts))
            self.assertIs(fn.pool,pool)

    def test_implicit_host_binding_creates_no_pool_and_freezes_affinity(self):
        function,grid=FUNCTIONS['right']
        with jit(function,compiler=compiler()) as fn:
            with patch('aks.target.Target.host',return_value=TARGET), \
                 patch('os.sched_getaffinity',return_value={4,6},create=True), \
                 patch('aks.topology.CpuTopology.host',return_value=CpuTopology((Cpu(4,1,0,4),Cpu(6,1,0,6)))), \
                 patch('aks.block_resources.worker_cache_bytes',return_value=768<<10), \
                 patch('aks.pool.NativePool',side_effect=AssertionError('binding created workers')), \
                 patch('aks.logical_tile_selection.select_binding',side_effect=unchanged):
                fn[grid]._bind_for_grid(self.arrays(),dict(precision='f16'))
            self.assertIsNone(fn.pool)
            self.assertEqual(fn.resources,ExecutionResources(TARGET,2,768<<10))
            with patch('aks.target.Target.host',side_effect=AssertionError('warm target query')), \
                 patch('os.sched_getaffinity',side_effect=AssertionError('warm affinity query'),create=True), \
                 patch('aks.block_resources.worker_cache_bytes',side_effect=AssertionError('warm cache query')), \
                 patch('aks.logical_tile_selection.select_binding',side_effect=unchanged):
                fn[grid]._bind_for_grid(self.arrays(),dict(precision='f16'))

    def test_explicit_tiles_still_freeze_resources_and_keep_values(self):
        function,grid=FUNCTIONS['right']
        with jit(function,compiler=compiler(),pool=SimpleNamespace(target=TARGET,cpus=(2,3))) as fn:
            with patch('aks.block_resources.worker_cache_bytes',return_value=786432), \
                 patch('aks.logical_tile_selection.select_binding',side_effect=unchanged):
                schema=fn[grid]._bind_for_grid(self.arrays(),dict(rows=17,precision='f16'))[2]
            self.assertEqual(dict(schema)['rows'],('int',17))
            self.assertEqual(fn.resources.workers,2)

    def test_explicit_resource_and_offline_target_are_authoritative(self):
        function,grid=FUNCTIONS['right'];values=self.arrays()
        types=tuple(TensorType(v.shape,t) for v,t in zip(values,('f32','f16','f32')))
        explicit=ExecutionResources(TARGET,3,None)
        with jit(function,compiler=compiler(),resources=explicit) as fn:
            with patch('aks.block_resources.worker_cache_bytes',side_effect=AssertionError('explicit cache query')), \
                 patch('aks.logical_tile_selection.select_binding',side_effect=unchanged):
                fn[grid]._bind_for_grid(values,dict(precision='f16'))
            self.assertIs(fn.resources,explicit)
        with jit(function,compiler=compiler(),target=TARGET) as fn:
            with patch('aks.target.Target.host',side_effect=AssertionError('offline host query')), \
                 patch('os.sched_getaffinity',side_effect=AssertionError('offline affinity query'),create=True), \
                 patch('aks.block_resources.worker_cache_bytes',side_effect=AssertionError('offline cache query')):
                fn[grid]._bind_for_grid(types,dict(precision='f16'),artifact=True)
            self.assertIsNone(fn.resources)
            self.assertIsNone(fn.pool)

    def test_unknown_cache_changed_pool_and_custom_paths_do_not_promote(self):
        function,grid=FUNCTIONS['right'];pool=SimpleNamespace(target=TARGET,cpus=(2,3))
        for mode in ('changed','custom','schedule'):
            with jit(function,compiler=compiler(),pool=pool,
                     schedule=Schedule() if mode=='schedule' else None) as fn:
                if mode=='changed':fn._logical_tile_context=ExecutionResources(TARGET,8,786432)
                with ExitStack() as stack:
                    stack.enter_context(patch('aks.block_resources.worker_cache_bytes',
                                              return_value=None if mode=='unknown' else 786432))
                    stack.enter_context(patch('aks.logical_tile_selection.select_binding',side_effect=unchanged))
                    if mode=='custom':
                        stack.enter_context(patch.object(fn,'_trace_bound',side_effect=fn._trace_bound))
                    fn[grid]._bind_for_grid(self.arrays(),dict(precision='f16'))
                self.assertIsNone(fn.resources,mode)
        with jit(unmarked,compiler=compiler(),pool=pool) as fn:
            with patch('aks.block_resources.worker_cache_bytes',return_value=None):
                fn[1]._bind_for_grid((np.ones((2,2),'f4'),)*2,{})
            self.assertEqual(fn.resources,ExecutionResources(TARGET,2,None))

    def test_unmarked_grid_freezes_single_numa_before_lazy_pool(self):
        topology=CpuTopology((Cpu(2,0,0,2),Cpu(4,0,0,4),Cpu(8,1,1,8)))
        arrays=(np.ones((2,2),'f4'),)*2
        for grids in ((1,8),(8,1)):
            with jit(unmarked,compiler=compiler()) as fn:
                with patch('aks.topology.CpuTopology.host',return_value=topology), \
                     patch('aks.target.Target.host',return_value=TARGET), \
                     patch('aks.block_resources.worker_cache_bytes',return_value=None) as cache:
                    fn[grids[0]]._bind_for_grid(arrays,{})
                self.assertEqual(fn.resources,ExecutionResources(TARGET,2,None))
                self.assertEqual(fn._execution_cpus,(2,4))
                cache.assert_called_once_with((2,4))
                pool=SimpleNamespace(cpus=(2,4),close=lambda:None)
                view=SimpleNamespace(cpus=(2,))
                pool._worker_view=lambda workers:view if workers==1 else pool
                with patch('aks.shared_pool.acquire',return_value=pool) as create:
                    self.assertIs(fn._get_pool(1),view)
                    create.assert_called_once_with(2,compiler=fn.compiler,cpus=(2,4))
                with patch('aks.topology.CpuTopology.host',side_effect=AssertionError('rediscovery')):
                    fn[grids[1]]._bind_for_grid(arrays,{})
                self.assertIs(fn._get_pool(2),pool)

    def test_grid_discovery_replaces_earlier_unbound_tile_estimate(self):
        topology=CpuTopology((Cpu(2,0,0,2),Cpu(4,0,0,4),Cpu(8,1,1,8)))
        function,grid=FUNCTIONS['right']
        with jit(function,compiler=compiler()) as fn:
            fn._logical_tile_context=ExecutionResources(TARGET,3,786432)
            with patch('aks.topology.CpuTopology.host',return_value=topology), \
                 patch('aks.target.Target.host',return_value=TARGET), \
                 patch('aks.block_resources.worker_cache_bytes',return_value=786432), \
                 patch('aks.logical_tile_selection.select_binding',side_effect=unchanged):
                fn[grid]._bind_for_grid(self.arrays(),dict(precision='f16'))
            self.assertEqual(fn.resources,ExecutionResources(TARGET,2,786432))
            self.assertIs(fn._logical_tile_context,fn.resources)
            self.assertEqual(fn._execution_cpus,(2,4))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeResourcesTests(unittest.TestCase):
    def test_automatic_and_explicit_contexts_have_identical_execution(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'auto-resources'
        compiler=Compiler(cache_dir=root/'cache')
        cpus=CpuTopology.host().select(2,policy='single-numa')
        original=os.sched_getaffinity(0);os.sched_setaffinity(0,cpus)
        rng=np.random.default_rng(26110850)
        try:
            cache=worker_cache_bytes(tuple(sorted(cpus)))
            self.assertIsNotNone(cache)
            for mode in ('supplied','lazy'):
                with ExitStack() as mode_stack:
                    pool=(mode_stack.enter_context(NativePool(2,cpus=cpus,compiler=compiler))
                          if mode=='supplied' else None)
                    target=pool.target if pool is not None else __import__('aks').Target.host()
                    resources=ExecutionResources(target,2,cache)
                    for kind,dtype in (('right','f16'),('right','bf16'),('blocked','f32')):
                        half={'f16':'f2','f32':'f4'}.get(dtype) or bfloat16_dtype()
                        shapes=(((2,97,65),(2,19,65),(2,19,97)) if kind=='right' else
                                ((2,97,65),(2,65,19),(2,97,19)))
                        guards=[guarded_copy(rng.normal(0,.1,s).astype(t)) for s,t in zip(shapes,('f4',half,'f4'))]
                        arrays=tuple(g.array for g in guards)
                        function,grid=FUNCTIONS[kind]
                        for backend in ('c','llvm'):
                            with ExitStack() as stack:
                                functions=[stack.enter_context(jit(function,compiler=compiler,pool=pool,
                                    backend=backend,**(dict(resources=resources) if explicit else {})))
                                           for explicit in (True,False)]
                                executables=[fn[grid].compile(*arrays,precision=dtype) for fn in functions]
                                self.assertEqual(functions[1].resources,resources)
                                self.assertEqual(dict(executables[0].logical_tiles),dict(executables[1].logical_tiles))
                                self.assertEqual(executables[0].workspace_bytes,executables[1].workspace_bytes)
                                workspace=guarded_empty((executables[0].workspace_bytes,),'u1')
                                stack.enter_context(patch('aks.grid_outputs.allocate_outputs',aligned_outputs))
                                calls=[stack.enter_context(exe.prepare(*arrays,precision=dtype,workspace=workspace.array))
                                       for exe in executables]
                                identities=[grid_execution_identity(call) for call in calls]
                                if identities[0]['digest']!=identities[1]['digest']:
                                    import json
                                    (root/'identity-mismatch.json').write_text(json.dumps(identities,indent=2)+'\n')
                                    changed=[key for key in identities[0]['contract']
                                             if identities[0]['contract'][key]!=identities[1]['contract'].get(key)]
                                    self.fail('execution identity differs: '+repr(changed))
                                with patch('aks.block_resources.worker_cache_bytes',side_effect=AssertionError('warm cache query')), \
                                     patch('aks.logical_tile_selection._search',side_effect=AssertionError('warm search')):
                                    for _ in range(2):
                                        expected=reference(kind,*arrays[:2],half);results=[]
                                        for call in calls:
                                            call()
                                            np.testing.assert_allclose(arrays[2],expected,rtol=.005,atol=5e-4)
                                            results.append(arrays[2].copy())
                                        np.testing.assert_array_equal(results[0].view('u4'),results[1].view('u4'))
                                        with functions[1][grid].prepare(*arrays,precision=dtype,workspace=workspace.array) as replay:
                                            replay()
                                        arrays[0][:]*=-.5
                                calls[1]()
                                expected=arrays[2].copy()
                                path=executables[1].export(root/f'{mode}-{kind}-{dtype}-{backend}')
                                with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('deployment compiled')):
                                    with FunctionBundle(path).load(pool=executables[1]._get_pool()) as loaded:
                                        loaded(*arrays,precision=dtype)
                                np.testing.assert_array_equal(arrays[2].view('u4'),expected.view('u4'))
                                for g in (*guards,workspace):g.check()
                                print('AUTO_RESOURCES_PASS',mode,kind,dtype,backend,cache,
                                      dict(executables[1].logical_tiles),identities[1]['digest'],flush=True)
        finally:
            os.sched_setaffinity(0,original)

if __name__=='__main__':unittest.main()
