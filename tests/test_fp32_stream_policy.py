"""Automatic streams, user constraints and compiler-free versioned deployment."""
import os
from pathlib import Path
from dataclasses import replace
import unittest
from unittest.mock import patch
from aks import Schedule, TensorType, Target, jit, FunctionBundle
from aks.block_policy import BlockPolicy
from aks.grid_context import grid_scope
from aks.grid_shared_packing import lower
from aks.grid_shared_launch import stage_sources, compile_shared_grid
from aks.vector_phases import walk
from examples.source_block_attention import attention
from test_auto_schedule import offline_compiler

TARGET=Target('aarch64-linux-gnu',features=('sve','sve2','sme','sme-f32f32','sme-fa64'),sve_bits=512,sme_bits=512)

def graph(n,q,k,*,mode='nonpositive-linear',policy=BlockPolicy()):
    schedule=Schedule(matrix_engine='sme',_block_policy=policy,_block_automatic=True)
    types=(TensorType((8,n,64),'f32'),)*4
    grid=((n+q-1)//q,8)
    with jit(attention,schedule=schedule) as fn:
        bound,_,_=fn._bind(types,dict(query_rows=q,key_rows=k,probability_dtype='f32',exp_approximation=mode),type_specs=True)
        with grid_scope(grid): kernel,_=fn._trace_bound(bound)
    return kernel,schedule,grid

class StreamPolicyTests(unittest.TestCase):
    def test_private_map_budget_uses_recorded_cache_and_exp_contract(self):
        from aks.fp32_stream_policy import private_map_budget
        from aks.ir import Kernel, input_tensor
        from aks.resources import ExecutionResources, compilation_resources
        a = input_tensor('a', (112, 64), 'f32')
        b = input_tensor('b', (64, 112), 'f32')
        positive = (a @ b).exp(approximation='nonpositive-linear')
        with compilation_resources(ExecutionResources(TARGET, 4, 192 * 1024)):
            self.assertEqual(private_map_budget(Kernel('maps', positive), TARGET, automatic=True), 49152)
            self.assertIsNone(private_map_budget(Kernel('maps', positive), TARGET, automatic=False))
            self.assertIsNone(private_map_budget(Kernel('strict', (a @ b).exp()), TARGET, automatic=True))
        with compilation_resources(ExecutionResources(TARGET, 4, 256 * 1024)):
            self.assertIsNone(private_map_budget(Kernel('maps', positive), TARGET, automatic=True))

    def test_geometry_selection_and_user_pipeline_bound(self):
        for n,q,k in ((97,32,36),(161,64,48),(192,64,48),(480,96,80)):
            for depth in ('auto',1,2,3,4):
                kernel,schedule,grid=graph(n,q,k,policy=BlockPolicy(pipeline=depth))
                plan=lower(kernel,schedule,TARGET,grid,domain_workers=2)
                self.assertIsNotNone(plan)
                ops=list(walk(plan.computation.body))
                factors={i.attrs['fp32_map_pipeline'] for i in ops if 'fp32_map_pipeline' in i.attrs}
                self.assertEqual(factors,set() if depth==1 else {2 if q<=32 else 4})
                self.assertEqual(any(i.attrs.get('column_register_extrema') for i in ops),q>32 and n%q==n%k==0)
                for backend in ('c','llvm'):self.assertTrue(tuple(stage_sources(plan,offline_compiler(),backend,TARGET)))

    def test_strict_exp_and_legacy_policy_remain_unselected(self):
        for mode,enabled in ((None,True),('nonpositive-linear',False)):
            kernel,schedule,grid=graph(161,64,48,mode=mode)
            plan=lower(kernel,schedule,TARGET,grid,domain_workers=2,_fp32_stream_policy=enabled)
            self.assertIsNotNone(plan)
            self.assertFalse(any(i.attrs.get('fp32_map_pipeline') or i.attrs.get('column_register_extrema')
                                 for i in walk(plan.computation.body)))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class StreamPolicyNativeTests(unittest.TestCase):
    def test_new_and_legacy_shared_bundles(self):
        import numpy as np
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'stream-policy'
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(110313)
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='single-numa'),compiler=compiler) as pool:
            for backend in ('c','llvm'):
                for n,q,k in ((97,32,36),(192,64,48),(480,96,80)):
                    inputs=[guarded_copy(rng.normal(0,.3,(8,n,64)).astype('f4')) for _ in range(3)]
                    output=guarded_empty((8,n,64),'f4'); args=tuple(x.array for x in inputs)+(output.array,)
                    kw=dict(query_rows=q,key_rows=k,probability_dtype='f32',exp_approximation='nonpositive-linear')
                    schedule=Schedule(matrix_engine='sme',_block_policy=BlockPolicy(),_block_automatic=True)
                    with jit(attention,compiler=compiler,pool=pool,backend=backend,schedule=schedule) as fn:
                        raw=replace(fn[((n+q-1)//q,8)].compile(*args,**kw),_shared=None)
                        current_plan=lower(raw.kernel,raw.core.schedule,pool.target,raw.grid,domain_workers=2)
                        current=compile_shared_grid(raw,_plan=current_plan)
                        legacy_plan=lower(raw.kernel,raw.core.schedule,pool.target,raw.grid,domain_workers=2,_fp32_stream_policy=False)
                        legacy=compile_shared_grid(raw,_plan=legacy_plan)
                        with legacy.prepare(*args,**kw) as old,current.prepare(*args,**kw) as new:
                            for repeat in range(2):
                                old(); expected=output.array.copy();output.array.fill(np.nan);new()
                                np.testing.assert_array_equal(output.array.view('u4'),expected.view('u4'))
                                inputs[0].array[...] *= -.5
                        for label,compiled in (('legacy',legacy),('auto',current)):
                            path=compiled.export(root/f'{backend}-{n}-{label}')
                            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('deployment compiled')):
                                bundle=FunctionBundle(path)
                                shared = bundle.manifest['shared_grid']
                                # Coalesced exports wrap the original stream policy version.
                                version = shared.get('export_version', shared.get('transpose_version', shared['version']))
                                self.assertEqual(version == 13, label == 'auto')
                                with legacy.prepare(*args,**kw) as old:old()
                                expected=output.array.copy()
                                with bundle.load(pool=pool) as entry:entry(*args,**kw)
                                np.testing.assert_array_equal(output.array.view('u4'),expected.view('u4'))
                    for g in (*inputs,output):g.check()
                    print('STREAM_POLICY_NATIVE_PASS',backend,n,q,k,flush=True)

    def test_private_exports_accept_old_and_new_native_kernels(self):
        import numpy as np
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        from contextlib import nullcontext
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'private-stream'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(25677)
        q, k, v = [guarded_copy(rng.normal(0, .3, (4, n, 64)).astype('f4'))
                   for n in (224, 256, 256)]
        out = guarded_empty(q.array.shape, 'f4')
        args = (q.array, k.array, v.array, out.array)
        opts = dict(query_rows=224, key_rows=256, probability_dtype='f32',
                    exp_approximation='nonpositive-linear')
        cpus = CpuTopology.host().select(2, policy='single-numa')
        with NativePool(2, cpus=cpus, compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                paths = []
                for old in (True, False):
                    suppress = patch('aks.fp32_stream_policy.private_map_budget', return_value=None)
                    with suppress if old else nullcontext():
                        with jit(attention, compiler=compiler, pool=pool, backend=backend) as fn:
                            compiled = fn[(1, 4)].compile(*args, **opts)
                            self.assertIsNone(compiled._shared)
                            paths.append(compiled.export(root / f'{backend}-{old}'))
                for repeat in range(2):
                    if repeat:
                        k.array[...] *= -.5
                    logits = q.array.astype('f8') @ k.array.astype('f8').transpose(0, 2, 1) / 8
                    weights = np.exp(logits - logits.max(axis=2, keepdims=True))
                    expected = weights / weights.sum(axis=2, keepdims=True) @ v.array.astype('f8')
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('recompiled')):
                        for index, path in enumerate(paths):
                            with FunctionBundle(path).load(pool=pool) as run:
                                out.array.fill(np.nan)
                                run(*args, **opts)
                            np.testing.assert_allclose(out.array, expected, atol=4e-6, rtol=3e-5)
                            if not index:
                                old_values = out.array.copy()
                            else:
                                np.testing.assert_array_equal(old_values.view('u4'), out.array.view('u4'))
                    for guarded in (q, k, v, out):
                        guarded.check()
