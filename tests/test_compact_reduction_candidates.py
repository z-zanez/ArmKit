"""Normal discovery, tuning cache and deployment for compact reduction alternatives."""
import os,unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from aks import (Tile,TensorType,ExecutionResources,jit,CpuTopology,FunctionBundle,TuningDatabase,bfloat16_dtype)
from aks import Buffer,load_block,store_block,program_id,constant_table
from aks.logical_tile_plans import inspect_candidates
from aks.logical_tiles import rank
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.logical_grid_report import validate_report
from aks.testing import guarded_copy,guarded_empty
from aks.logical_candidates import compact_reduction
from test_packed_right_reuse import fanout,launch
from test_auto_schedule import TARGET
from test_candidate_plan_reuse import compiler
def aligned_source(a:Buffer,b:Buffer,out:Buffer,rows=Tile('a',1),reduction=Tile('a',2,'reduction')):
    head,first=program_id(1),program_id(0)*rows
    result=constant_table((0.,)).broadcast_to((rows,b.shape[2]))
    for block in range((a.extent(2)+reduction-1)//reduction):
        left=load_block(a,(head,first,block*reduction),(1,rows,reduction)).reshape(rows,reduction)
        left=left.reshape(rows,reduction//32,32).reshape(rows,reduction)
        right=load_block(b,(head,block*reduction,0),(1,reduction,b.shape[2])).reshape(reduction,b.shape[2])
        result=result+left@right
    store_block(out,(head,first,0),result.reshape(1,rows,b.shape[2]))

class CompactReductionTests(unittest.TestCase):
    def test_minimal_equal_trip_alternative(self):
        specs=dict(rows=Tile('a',1),reduction=Tile('a',2,'reduction'))
        resources=ExecutionResources(TARGET,2,768<<10)
        for extent in range(1,258):
            tensors={'a':TensorType((2,64,extent))}
            for width in (1,2,4,16,32,64,128):
                original=rank(specs,{'a':tensors['a'].shape},lanes=16,workers=2,cache_bytes=768<<10,
                              fixed=dict(rows=32,reduction=width))
                candidate=compact_reduction(original[0]['tiles'],specs,tensors,{},resources)
                result=(candidate or original[0]['tiles'])['reduction'];trips=(extent+width-1)//width
                self.assertEqual((extent+result-1)//result,trips)
                self.assertLessEqual(result,width)
                if result>1:self.assertGreater((extent+result-2)//(result-1),trips)
    def test_explicit_empty_and_target_boundaries(self):
        specs=dict(rows=Tile('a',1),reduction=Tile('a',2,'reduction'))
        resources=ExecutionResources(TARGET,2,768<<10)
        for extent,fixed,target in ((93,{'reduction':32},TARGET),(0,{},TARGET),(93,{},replace(TARGET,sme_bits=None))):
            tensors={'a':TensorType((2,47,extent))}
            original=rank(specs,{'a':tensors['a'].shape},lanes=16,workers=2,cache_bytes=768<<10,fixed=dict(rows=32,reduction=32))
            result=compact_reduction(original[0]['tiles'],specs,tensors,fixed,replace(resources,target=target))
            self.assertIsNone(result)
    def test_discovery_preserves_default_and_explicit_tiles(self):
        args=tuple(TensorType(s) for s in ((2,47,93),(2,93,24),(2,47,93),(2,47,24)))
        for dtype in ('f32','f16','bf16','i8'):
            comp=compiler()
            with jit(fanout,compiler=comp,resources=ExecutionResources(TARGET,2,768<<10)) as fn:
                entry=fn[launch];options=dict(dtype=dtype,share_left=False)
                before=entry._bind_for_grid(args,options,artifact=True)[2]
                with patch.object(comp,'_build_artifact',side_effect=AssertionError('inspection compiled')):
                    report=inspect_candidates(entry,args,options,limit=4)
                    self.assertEqual(entry._bind_for_grid(args,options,artifact=True)[2],before)
                    anchor=report['considered'][0]['tiles'];width=anchor['reduction']
                    compact=(93+(93+width-1)//width-1)//((93+width-1)//width)
                    self.assertIn(anchor|{'reduction':compact},[r['tiles'] for r in report['candidates']])
                    self.assertEqual(len(inspect_candidates(entry,args,options,limit=1)['considered']),1)
                    fixed=inspect_candidates(entry,args,options|dict(reduction=32),limit=4)
                    self.assertTrue(all(r['tiles']['reduction']==32 for r in fixed['candidates']))
    def test_incompatible_geometry_keeps_legal_anchor(self):
        args=tuple(TensorType(s) for s in ((2,47,93),(2,93,24),(2,47,24)))
        with jit(aligned_source,compiler=compiler(),resources=ExecutionResources(TARGET,2,768<<10)) as fn:
            entry=fn[launch]
            before=entry._bind_for_grid(args,{},artifact=True)[2]
            width=dict(before)['reduction'][1];trips=(93+width-1)//width
            tight=(93+trips-1)//trips
            report=inspect_candidates(entry,args,{},limit=8)
            self.assertEqual(report['candidates'][0]['tiles']['reduction'],width)
            self.assertTrue(any(r['status']=='unsupported' and r['tiles']['reduction']==tight
                                for r in report['considered']))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeCompactReductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global ROOT
        ROOT=Path(os.environ['AKS_TEST_ARTIFACTS'])/'compact-reduction'
        ROOT.mkdir(parents=True,exist_ok=True)

    def test_tuning_cache_replay_and_export(self):
        rng=np.random.default_rng(26110880);bfloat16_dtype()
        comp=Compiler(cache_dir=ROOT/'native-cache')
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='single-numa'),compiler=comp) as pool:
            for backend in ('c','llvm'):
                for dtype in ('f32','f16','bf16','i8'):
                    inputs=[guarded_copy(rng.normal(0,.25,s).astype('f4')) for s in ((2,47,93),(2,93,24),(2,47,93))]
                    if dtype=='i8':
                        for g in inputs:g.array[:]=rng.integers(-8,9,g.array.shape)
                    output=guarded_empty((2,47,24),'f4');output.array.fill(-7)
                    arrays=tuple(g.array for g in inputs)+(output.array,)
                    kind=bfloat16_dtype() if dtype=='bf16' else {'f32':'float32','f16':'float16','i8':'int8'}[dtype]
                    def reference():
                        a,b,c=[(v*.5).astype(kind).astype('f8') for v in arrays[:3]]
                        return a@b+c@b
                    with jit(fanout,compiler=comp,pool=pool,backend=backend,
                            resources=ExecutionResources(pool.target,2,768<<10)) as fn:
                        options=dict(dtype=dtype,share_left=False,reference=None,input_reference={1:{'output':reference()}},
                            rtol=5e-5,atol=5e-5,environment={'scope':'compact-reduction'},database=TuningDatabase(ROOT/f'{backend}-{dtype}.sqlite'),
                            tuning=dict(rounds=4,repetitions=1,warmups=1,max_candidates=4,objective='native',max_seconds=900))
                        anchor=fn[launch].compile(*arrays,dtype=dtype,share_left=False).logical_tiles['reduction']
                        trips=(93+anchor-1)//anchor
                        expected_width=(93+trips-1)//trips
                        result=fn[launch].tune(*arrays,**options)
                        try:
                            report=validate_report(result.report)
                            widths=[r['tiles']['reduction'] for r in report['request']['candidates']]
                            self.assertIn(expected_width,widths)
                            np.testing.assert_array_equal(output.array,-7)
                            saved=result.compiled.export(ROOT/f'bundle-{backend}-{dtype}')
                            result.call();np.testing.assert_allclose(output.array,reference(),rtol=5e-5,atol=5e-5)
                        finally:result.call.close()
                        inputs[0].array[:]*=-.5;options['input_reference']={1:{'output':reference()}}
                        with patch('aks.logical_grid_tuning.paired_rounds',side_effect=AssertionError('cache retimed')):
                            reused=fn[launch].tune(*arrays,**options)
                        try:
                            self.assertTrue(reused.reused);reused.call()
                            np.testing.assert_allclose(output.array,reference(),rtol=5e-5,atol=5e-5)
                        finally:reused.call.close()
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('deployment compiled')):
                            with FunctionBundle(saved).load(pool=pool) as deployed:
                                deployed(*arrays,dtype=dtype,share_left=False)
                        np.testing.assert_allclose(output.array,reference(),rtol=5e-5,atol=5e-5)
                    for guard in (*inputs,output):guard.check()
                    print('COMPACT_REDUCTION_TUNING',backend,dtype,widths,flush=True)
    def test_caller_workspace_uses_feasible_compact_candidate(self):
        rng=np.random.default_rng(26110890);bfloat16_dtype()
        comp=Compiler(cache_dir=ROOT/'cache')
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='single-numa'),compiler=comp) as pool:
            for backend in ('c','llvm'):
                for dtype in ('f16','i8'):
                    inputs=[guarded_copy(rng.integers(-8,9,s).astype('f4')) for s in ((2,47,19),(2,19,24),(2,47,19))]
                    output=guarded_empty((2,47,24),'f4');output.array.fill(-7)
                    arrays=tuple(g.array for g in inputs)+(output.array,)
                    kind={'f16':'float16','i8':'int8'}[dtype]
                    a,b,c=[(v*.5).astype(kind).astype('f8') for v in arrays[:3]]
                    expected=a@b+c@b
                    with jit(fanout,compiler=comp,pool=pool,backend=backend,
                             resources=ExecutionResources(pool.target,2,768<<10)) as fn:
                        options=dict(dtype=dtype,share_left=False)
                        anchor=fn[launch].compile(*arrays,**options)
                        tiles=dict(anchor.logical_tiles);before=tiles['reduction']
                        count=(19+before-1)//before;tiles['reduction']=(19+count-1)//count
                        compact=fn[launch].compile(*arrays,**(options|tiles))
                        self.assertLess(compact.workspace_bytes,anchor.workspace_bytes)
                        workspace=guarded_empty(compact.workspace_bytes,'u1')
                        settings=dict(options,reference=None,input_reference={1:{'output':expected}},
                            workspace=workspace.array,rtol=5e-5,atol=5e-5,
                            environment={'scope':'compact-reduction-budget'},
                            database=TuningDatabase(ROOT/f'{backend}-{dtype}.sqlite'),
                            tuning=dict(rounds=2,repetitions=1,warmups=0,max_candidates=2,objective='native',max_seconds=900))
                        np.testing.assert_array_equal(output.array,-7)
                        result=fn[launch].tune(*arrays,**settings)
                        try:
                            self.assertEqual(dict(result.compiled.logical_tiles),tiles)
                            result.call();np.testing.assert_allclose(output.array,expected,rtol=5e-5,atol=5e-5)
                        finally:result.call.close()
                        for guard in (*inputs,output,workspace):guard.check()
                        print('COMPACT_REDUCTION_BUDGET',backend,dtype,anchor.workspace_bytes,compact.workspace_bytes,flush=True)

if __name__=='__main__':
    unittest.main()
