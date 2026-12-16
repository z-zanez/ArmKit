import unittest
import os
from types import SimpleNamespace
from unittest.mock import patch
from aks import Tile, TensorType, jit
from aks.logical_tiles import choose, candidates, rank
from test_fp32_stream_policy import TARGET
from examples.source_block_attention import attention


class LogicalTileTests(unittest.TestCase):
    def test_offline_resource_budget_does_not_invent_affinity(self):
        from aks.logical_tiles import planning_resources
        with patch('os.sched_getaffinity',side_effect=AssertionError('offline affinity query'),create=True), \
             patch('aks.target.Target.host',side_effect=AssertionError('offline target query')):
            resources=planning_resources(SimpleNamespace(target=TARGET),workers=32,allow_host_queries=False)
            self.assertEqual(resources.workers,32)
            self.assertIsNone(resources.cache_bytes)
            with self.assertRaisesRegex(ValueError,'explicit target'):
                planning_resources(SimpleNamespace(),workers=32,allow_host_queries=False)
        pool=SimpleNamespace(target=TARGET,cpus=(4,5))
        with self.assertRaisesRegex(ValueError,'supplied pool'):
            planning_resources(SimpleNamespace(pool=pool),workers=4)

    def test_resident_domain_is_charged_instead_of_one_panel(self):
        specs={'rows':Tile('x',1),'cols':Tile('y',1,'reduction')}
        rows=rank(specs,{'x':(128,512,48),'y':(128,512,48)},
                  lanes=16,workers=16,cache_bytes=768<<10)
        entry=next(r for r in rows if r['tiles']=={'rows':128,'cols':128})
        self.assertEqual(entry['cache_mode'],'resident-domain')
        self.assertEqual(entry['input_residency_bytes'],2*512*48*4)
        self.assertEqual(entry['working_set_bytes'],entry['private_bytes']+entry['input_residency_bytes'])
        streamed=rank(specs,{'x':(128,2048,48),'y':(128,2048,48)},
                      lanes=16,workers=16,cache_bytes=768<<10)
        entry=next(r for r in streamed if r['tiles']=={'rows':128,'cols':128})
        self.assertEqual(entry['cache_mode'],'streamed-panels')
        self.assertEqual(entry['input_residency_bytes'],2*128*48*4)

    def test_equal_work_prefers_fewer_tasks_after_resource_checks(self):
        specs={'rows':Tile('x',1),'cols':Tile('y',1,'reduction')}
        # Deliberately not the performance study's shapes or feature width.
        for n in (384,768,1152):
            rows=rank(specs,{'x':(128,n,48),'y':(128,n,48)},
                      lanes=16,workers=16,cache_bytes=768<<10)
            for left,right in zip(rows,rows[1:]):
                if left['cache_fit'] and right['cache_fit'] and left['estimated_work']==right['estimated_work']:
                    self.assertLessEqual(left['compute_tasks'],right['compute_tasks'])
            reverse=rank(dict(reversed(tuple(specs.items()))),
                {'x':(128,n,48),'y':(128,n,48)},lanes=16,workers=16,cache_bytes=768<<10)
            self.assertEqual(rows[0]['tiles'],reverse[0]['tiles'])

    def test_generic_candidates_and_budget(self):
        specs={'rows':Tile('x',1),'cols':Tile('y',1,'reduction')}
        for n in (97,160,317,640,1025,1440,1600,2049):
            shapes={'x':(768,n,64),'y':(768,n,64)}
            for lanes in (4,8,16):
                result=choose(specs,shapes,lanes=lanes,workers=32,cache_bytes=1<<20)
                self.assertTrue(all(v in candidates(n,lanes) for v in result.values()))
                if n%(2*lanes):self.assertEqual(result['rows'],2*lanes)
                renamed=choose({'a':Tile('a',1),'b':Tile('b',1,'reduction')},
                    {'a':shapes['x'],'b':shapes['y']},lanes=lanes,workers=32,cache_bytes=1<<20)
                self.assertEqual(tuple(result.values()),tuple(renamed.values()))
        shapes={'x':(768,1600,64),'y':(768,1600,64)}
        small=choose(specs,shapes,lanes=16,workers=32,cache_bytes=128<<10)
        large=choose(specs,shapes,lanes=16,workers=32,cache_bytes=1<<20)
        self.assertNotEqual(small,large)

    def test_normal_binding_and_explicit_override(self):
        types=(TensorType((8,97,64),'f32'),)*4
        with jit(attention,target=TARGET) as fn:
            bound,_,schema=fn._bind(types,dict(probability_dtype='f32'),type_specs=True)
            self.assertIsInstance(bound.arguments['query_rows'],int)
            self.assertIsInstance(bound.arguments['key_rows'],int)
            from aks.source_grid import GridFunction
            grid=GridFunction(fn,lambda m:((m['q'].shape[1]+m['query_rows']-1)//m['query_rows'],m['q'].shape[0]))
            self.assertEqual(grid._resolve(schema)[1],8)
            fn.pool=SimpleNamespace(target=TARGET,cpus=(0,))
            with patch('aks.block_resources.worker_cache_bytes',side_effect=AssertionError('replanned after lazy pool')):
                _,_,again=fn._bind(types,dict(probability_dtype='f32'),type_specs=True)
            self.assertEqual(schema,again)
            fixed,_,_=fn._bind(types,dict(query_rows=17,key_rows=29),type_specs=True)
            self.assertEqual((fixed.arguments['query_rows'],fixed.arguments['key_rows']),(17,29))
            with self.assertRaises(ValueError):fn._bind(types,dict(key_rows=0),type_specs=True)

    def test_trace_cache_retains_descriptor_identity(self):
        from aks.source_dependencies import dependency_key
        with jit(attention,target=TARGET) as fn:
            self.assertIsNotNone(dependency_key(fn.definition))

    def test_fixed_dimension_and_invalid_axes(self):
        specs={'rows':Tile('x',1),'cols':Tile('y',1,'reduction')}
        result=choose(specs,{'x':(2,97,64),'y':(2,161,64)},lanes=16,
                      workers=32,cache_bytes=1<<20,fixed={'rows':17})
        self.assertEqual(result['rows'],17)
        with self.assertRaises(ValueError):
            choose(specs,{'x':(3,), 'y':(3,)},lanes=16,workers=1,cache_bytes=1<<20)

    def test_offline_wide_dtype_does_not_query_host(self):
        with jit(attention,target=TARGET) as fn:
            with patch('aks.target.Target.host',side_effect=AssertionError('offline host query')):
                _,_,schema=fn._bind((TensorType((8,97,64),'f64'),)*4,
                                    dict(probability_dtype='f32'),type_specs=True)
            self.assertEqual(dict(schema)['query_rows'],('int',16))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class LogicalTileNativeTests(unittest.TestCase):
    def test_automatic_entry_fresh_inputs_and_export(self):
        import numpy as np
        from pathlib import Path
        from aks import CpuTopology, FunctionBundle
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'logical-tiles'
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(110355)
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='single-numa'),compiler=compiler) as pool:
            for backend in ('c','llvm'):
                for m,n in ((97,161),(320,320)):
                    inputs=[guarded_copy(rng.normal(0,.3,shape).astype('f4'))
                            for shape in ((8,m,64),(8,n,64),(8,n,64))]
                    output=guarded_empty((8,m,64),'f4')
                    arrays=tuple(g.array for g in inputs)+(output.array,)
                    kwargs=dict(probability_dtype='f32',exp_approximation='nonpositive-linear')
                    with jit(attention,compiler=compiler,pool=pool,backend=backend) as fn:
                        exe=fn[lambda d:((d['q'].shape[1]+d['query_rows']-1)//d['query_rows'],8)].compile(*arrays,**kwargs)
                        with exe.prepare(*arrays,**kwargs) as call:
                            for repeat in range(2):
                                call()
                                for head in (0,7):
                                    q,k,v=(g.array[head].astype('f8') for g in inputs)
                                    score=q@k.T/8;prob=np.exp(score-score.max(1,keepdims=True))
                                    ref=prob/prob.sum(1,keepdims=True)@v
                                    self.assertLess(np.linalg.norm(output.array[head]-ref)/np.linalg.norm(ref),3e-5)
                                inputs[0].array[...] *= -.5
                            call();expected=output.array.copy()
                        path=exe.export(root/f'{backend}-{m}-{n}')
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('compiled at deployment')):
                            with FunctionBundle(path).load(pool=pool) as deployed:
                                deployed(*arrays,**kwargs)
                                np.testing.assert_array_equal(output.array.view('u4'),expected.view('u4'))
                        print('LOGICAL_TILE_PASS',backend,m,n,
                              {k:v[1] for k,v in exe.core.argument_schema if k in ('query_rows','key_rows')},flush=True)
                    for g in (*inputs,output):g.check()
