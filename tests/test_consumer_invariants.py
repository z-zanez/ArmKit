"""Bounded phase reuse preserves changing rows and completed snapshot effects."""
from types import SimpleNamespace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import input_tensor, select
from aks.consumer_reduction import _invariant_nodes


def driver(*saved):
    return SimpleNamespace(materialized={n: (i*4096, 'f32') for i,n in enumerate(saved)},
        filling_materialized=set(),region_values={},completed_capture_effect=lambda _:False)


class ConsumerInvariants(unittest.TestCase):
    def test_maximal_captured_broadcast_reused(self):
        x = input_tensor('x',(33,17))
        a,b = (input_tensor(n,(1,17)) for n in ('a','b'))
        shift = select(a>b,a,b)
        self.assertEqual(_invariant_nodes(driver(x,a,b),(x-shift).exp()),(shift,))

    def test_public_values_and_division_are_not_speculated(self):
        x = input_tensor('x',(33,17))
        a,b = (input_tensor(n,(1,17)) for n in ('a','b'))
        self.assertFalse(_invariant_nodes(driver(x),(x-a).exp()))
        self.assertFalse(_invariant_nodes(driver(x,a,b),(x-a/b).exp()))

    def test_pressure_budget_short_loops_and_coordinates(self):
        x = input_tensor('x',(33,17))
        a,b,c = (input_tensor(n,(1,17)) for n in ('a','b','c'))
        self.assertFalse(_invariant_nodes(driver(x,a,b,c),((x-a)*(x-b)*(x-c)).exp()))
        short = input_tensor('short',(7,17))
        self.assertFalse(_invariant_nodes(driver(short,a),(short-a).exp()))
        rows = input_tensor('rows',(33,1))
        self.assertFalse(_invariant_nodes(driver(x,rows),(x-rows).exp()))

    def test_saved_views_and_unfinished_producers(self):
        x = input_tensor('x',(33,17))
        a = input_tensor('a',(17,1))
        view = a.T
        self.assertEqual(_invariant_nodes(driver(x,a),(x-view).exp()),(view,))
        d = driver(x,view)
        d.filling_materialized.add(view)
        self.assertFalse(_invariant_nodes(d,(x-view).exp()))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeConsumerInvariants(unittest.TestCase):
    def test_broadcast_views_fresh_snapshots_and_loop_trips(self):
        import numpy as np
        from aks import Kernel, Schedule, for_loop
        from aks import consumer_reduction
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty

        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'consumer-invariants'
        compiler = Compiler(cache_dir=root/'cache')
        rng = np.random.default_rng(3113)
        for backend in ('llvm','c'):
            for dtype in ('bf16','f16'):
                for two in (False,True):
                    with self.subTest(backend=backend,dtype=dtype,two=two):
                        x = input_tensor('x',(33,17))
                        w = input_tensor('w',(33,33),dtype)
                        a = input_tensor('a',(17,1) if two else (1,17))
                        b = input_tensor('b',(17,) if two else (1,17))
                        count = input_tensor('count',(),'i32')
                        def body(i,state,w,a,b):
                            if two: a = a.T
                            centered = state*.01-select(a>b,a,b)
                            if two: centered = centered*(1+a*.03+b*.02)
                            p = centered.exp()
                            return w@p.cast(dtype)*.1+p.sum(0,keepdims=True,order='ordered')*.001
                        graph = Kernel('consumer_invariant_views',for_loop(count,x,body,captures=(w,a,b)))
                        schedule = Schedule(matrix_engine='sme',tile=(16,64,32),workspace_reuse=True,
                            state_rotation=True,bf16_mode='sme-standard' if dtype=='bf16' else 'strict')
                        with patch.object(consumer_reduction,'_invariant_cache',return_value={}):
                            baseline = compiler.build(graph,backend=backend,schedule=schedule)
                        original, decisions = consumer_reduction._invariant_cache, []
                        def traced(*args,**kwargs):
                            result = original(*args,**kwargs)
                            decisions.append(len(result))
                            return result
                        with patch.object(consumer_reduction,'_invariant_cache',side_effect=traced):
                            candidate = compiler.build(graph,backend=backend,schedule=schedule)
                        self.assertIn(2 if two else 1,decisions)
                        data = dict(x=guarded_copy(rng.normal(0,.3,x.shape).astype('f4')),
                            w=guarded_copy(rng.normal(0,.02,w.shape).astype(w.dtype.numpy_name)),
                            a=guarded_copy(np.zeros(a.shape,'f4')),b=guarded_copy(np.zeros(b.shape,'f4')),
                            count=guarded_copy(np.array(0,'i4')))
                        outputs = [guarded_empty(x.shape,'f4') for _ in range(2)]
                        scratch = [guarded_empty((e.workspace_bytes,),'u1') for e in (baseline,candidate)]
                        calls = [e.prepare(**{k:v.array for k,v in data.items()},outputs=(out.array,),workspace=ws.array)
                                 for e,out,ws in zip((baseline,candidate),outputs,scratch)]
                        for trips in (-1,0,1,3):
                            data['count'].array[...] = trips
                            for name in ('x','a','b'): data[name].array[...] = rng.normal(0,.1,data[name].array.shape)
                            for call in calls: call()
                            np.testing.assert_array_equal(outputs[0].array.view('u4'),outputs[1].array.view('u4'))
                            expected = graph.interpret(**{k:v.array for k,v in data.items()})[0]
                            np.testing.assert_allclose(outputs[1].array,expected,rtol=.005,atol=3e-5)
                            for guard in (*data.values(),*outputs,*scratch): guard.check()


if __name__ == '__main__':
    unittest.main()
