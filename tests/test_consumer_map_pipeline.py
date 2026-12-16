"""Ordering and closure of the exp/SME software pipeline."""
import unittest
import os
from pathlib import Path
from unittest.mock import patch

from aks import Schedule, Target, TensorType, jit
from aks.vector_phases import walk
from aks import consumer_map_pipeline


class ConsumerMapPipelineTests(unittest.TestCase):
    def test_closed_carried_maps_emit_both_backends(self):
        from aks.block_policy import DEFAULT_POLICY
        from aks.grid_shared_packing import lower
        from aks.grid_context import grid_scope
        from aks.grid_shared_launch import stage_sources
        from test_auto_schedule import offline_compiler
        from examples.source_block_attention import attention
        schedule = Schedule(matrix_engine='sme', _block_policy=DEFAULT_POLICY, _block_automatic=True)
        types = (TensorType((8,64,64),'f32'),) * 4
        with jit(attention, schedule=schedule) as fn:
            bound, _, _ = fn._bind(types, dict(query_rows=32,key_rows=32,probability_dtype='f32',exp_approximation='nonpositive-linear'), type_specs=True)
            with grid_scope((2,8)):
                graph, _ = fn._trace_bound(bound)
        target = Target('aarch64-linux-gnu',features=('sve','sve2','sme','sme-f32f32','sme-fa64'),sve_bits=512,sme_bits=512)
        real = consumer_map_pipeline.lower
        selected = []
        def enabled(*args, **kwargs):
            result = real(*args, **kwargs, enabled=True, factor=factor)
            if result is not None: selected.append(result)
            return result
        for factor in (2, 4, 8):
            for backend in ('c','llvm'):
                selected.clear()
                with patch.object(consumer_map_pipeline,'lower',enabled):
                    plan = lower(graph,schedule,target,(2,8),domain_workers=2)
                    self.assertIsNotNone(plan)
                self.assertTrue(selected)
                loops = [i for body,_ in selected for i in walk(body) if i.op=='reduce_group']
                expected_accs=1+factor
                self.assertTrue(any(len(i.attrs['accs'])==expected_accs and i.attrs['extent']==32//factor-1 for i in loops))
                self.assertTrue(tuple(stage_sources(plan, offline_compiler(), backend, target)))
        baseline = tuple(stage_sources(lower(graph,schedule,target,(2,8),domain_workers=2,_fp32_stream_policy=False),offline_compiler(),'llvm',target))
        with patch.object(consumer_map_pipeline,'lower',return_value=None):
            previous = tuple(stage_sources(lower(graph,schedule,target,(2,8),domain_workers=2,_fp32_stream_policy=False),offline_compiler(),'llvm',target))
        from hashlib import sha256
        self.assertEqual(tuple(sha256(source.encode()).hexdigest() for _,source,_ in baseline),
                         tuple(sha256(source.encode()).hexdigest() for _,source,_ in previous))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class ConsumerMapPipelineNativeTests(unittest.TestCase):
    def test_exact_replay_and_tail_guards(self):
        import numpy as np
        from aks import CpuTopology, FunctionBundle
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        from aks.block_policy import DEFAULT_POLICY
        from examples.source_block_attention import attention
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'consumer-map-pipeline'
        compiler = Compiler(cache_dir=root/'cache')
        schedule = Schedule(matrix_engine='sme', _block_policy=DEFAULT_POLICY, _block_automatic=True)
        real = consumer_map_pipeline.lower
        factor = int(os.environ.get('AKS_TEST_PIPELINE_FACTOR','4'))
        choices = []
        def enabled(*args, **kwargs):
            result = real(*args, **kwargs, enabled=True, factor=factor)
            if result is not None: choices.append(True)
            return result
        rng = np.random.default_rng(110334)
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='single-numa'),compiler=compiler) as pool:
            for backend in ('c','llvm'):
                for n,key in ((64,32),(65,36),(96,40)):
                    guards = [guarded_copy(rng.normal(0,.3,(8,n,64)).astype('f4')) for _ in range(3)]
                    out = guarded_empty((8,n,64),'f4')
                    arrays = tuple(g.array for g in guards)+(out.array,)
                    kwargs = dict(query_rows=32,key_rows=key,probability_dtype='f32',exp_approximation='nonpositive-linear')
                    with jit(attention,compiler=compiler,pool=pool,backend=backend,schedule=schedule) as old_fn, jit(attention,compiler=compiler,pool=pool,backend=backend,schedule=schedule) as new_fn:
                        with patch.object(consumer_map_pipeline,'lower',return_value=None):
                            old = old_fn[((n+31)//32,8)].compile(*arrays,**kwargs)
                        choices.clear()
                        from aks.grid_shared_packing import lower
                        from aks.grid_shared_launch import compile_shared_grid
                        from dataclasses import replace
                        ordinary = replace(old, _shared=None)
                        with patch.object(consumer_map_pipeline,'lower',enabled):
                            plan = lower(ordinary.kernel, ordinary.core.schedule, pool.target, ordinary.grid, domain_workers=2)
                            self.assertIsNotNone(plan)
                            new = compile_shared_grid(ordinary, _plan=plan)
                        self.assertTrue(choices, (backend,n,key))
                        with old.prepare(*arrays,**kwargs) as control,new.prepare(*arrays,**kwargs) as call:
                            for _ in range(2):
                                control(); expected=out.array.copy(); out.array.fill(np.nan); call()
                                np.testing.assert_array_equal(out.array.view('u4'),expected.view('u4'))
                                guards[0].array[...] *= -.5
                        # Candidate remains internal: reconstruction must run
                        # under the same compiler policy as its generation.
                        with patch.object(consumer_map_pipeline,'lower',enabled):
                            path = new.export(root/f'{backend}-{n}-{key}')
                            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('replay compiled')):
                                with FunctionBundle(path).load(pool=pool) as loaded:
                                    with old.prepare(*arrays,**kwargs) as control: control()
                                    expected = out.array.copy()
                                    loaded(*arrays,**kwargs)
                                    np.testing.assert_array_equal(out.array.view('u4'),expected.view('u4'))
                        for guard in (*guards,out): guard.check()


if __name__ == '__main__': unittest.main()
