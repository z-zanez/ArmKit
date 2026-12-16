"""Retained expression budgets follow inclusive execution lifetimes."""
import os
from pathlib import Path
import unittest
from aks import Kernel, Schedule, for_loop, input_tensor
from aks.region_reuse import shared_expressions


class PeakRetentionTests(unittest.TestCase):
    def fixture(self):
        a, b = (input_tensor(name, (32, 256)).exp() for name in ('a', 'b'))
        return a, b, (a.sum(0), a.sum(1), b.sum(0), b.sum(1))

    def test_disjoint_scans_fit_one_cache_budget(self):
        a, b, outputs = self.fixture()
        graph = Kernel('disjoint', outputs)
        self.assertEqual(shared_expressions(graph.nodes, {}, groups=tuple((n,) for n in outputs),
                                            byte_limit=32768), {a, b})

    def test_overlapping_scans_need_two_caches(self):
        _, _, outputs = self.fixture()
        graph = Kernel('overlap', outputs)
        groups = tuple((outputs[i],) for i in (0, 2, 1, 3))
        self.assertEqual(len(shared_expressions(graph.nodes, {}, groups=groups, byte_limit=32768)), 1)

    def test_touching_scan_requires_both_allocations(self):
        a, b, _ = self.fixture()
        outputs = (a.sum(0), (a+b).sum(1), b.sum(0))
        graph = Kernel('touching', outputs)
        self.assertEqual(len(shared_expressions(graph.nodes, {}, groups=tuple((n,) for n in outputs),
                                                byte_limit=32768)), 1)

    def test_exclusions_and_alignment_are_preserved(self):
        a, b, outputs = self.fixture()
        graph = Kernel('excluded', outputs)
        self.assertEqual(shared_expressions(graph.nodes, {}, groups=tuple((n,) for n in outputs),
                                            byte_limit=32768, exclude=(a,)), {b})
        self.assertFalse(shared_expressions(graph.nodes, {}, byte_limit=32767))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativePeakRetentionTests(unittest.TestCase):
    def test_independent_matrix_chains_fresh_inputs_and_zero_trips(self):
        import numpy as np
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'retention-peak'
        compiler = Compiler(cache_dir=root/'cache')
        rng = np.random.default_rng(291525)
        for backend in ('llvm', 'c'):
            for dtype, rows, width in (('bf16',256,32), ('bf16',129,65), ('f16',64,128)):
                with self.subTest(backend=backend, dtype=dtype, rows=rows, width=width):
                    states = tuple(input_tensor('x'+str(i),(rows,width)) for i in range(4))
                    w = input_tensor('w',(rows,rows),dtype)
                    count = input_tensor('count',(),'i32')
                    def body(i,*values):
                        outputs=[]
                        for state in values[:-1]:
                            p=(state*.01).exp()
                            outputs.append((p.cast(dtype).T @ values[-1]).T*.1
                                           +p.sum(0,keepdims=True,order='ordered')*.001)
                        return tuple(outputs)
                    graph=Kernel('chains',for_loop(count,states,body,captures=(w,)))
                    schedule=Schedule(matrix_engine='sme',tile=(16,64,32),workspace_reuse=True,
                        state_rotation=True,bf16_mode='sme-standard' if dtype=='bf16' else 'strict')
                    exe=compiler.build(graph,backend=backend,schedule=schedule)
                    data={n.attr('name'):guarded_copy(np.zeros(n.shape,'f4')) for n in states}
                    data['w']=guarded_copy(rng.normal(0,.01,w.shape).astype(w.dtype.numpy_name))
                    data['count']=guarded_copy(np.array(0,'i4'))
                    output=[guarded_empty(n.shape,'f4') for n in states]
                    scratch=guarded_empty((exe.workspace_bytes,),'u1')
                    call=exe.prepare(**{k:g.array for k,g in data.items()},
                                     outputs=tuple(g.array for g in output),workspace=scratch.array)
                    for trips in (-1,0,1,3):
                        data['count'].array[...]=trips
                        for n in states:data[n.attr('name')].array[...]=rng.normal(0,.2,n.shape)
                        call()
                        expected=[data[n.attr('name')].array.astype('f8') for n in states]
                        for _ in range(max(trips,0)):
                            updated=[]
                            for state in expected:
                                p=np.exp(state*.01)
                                product=(p.astype(w.dtype.numpy_name).astype('f8').T @ data['w'].array.astype('f8')).T
                                updated.append(product*.1+p.sum(0,keepdims=True)*.001)
                            expected=updated
                        for actual,wanted in zip(output,expected):
                            np.testing.assert_allclose(actual.array,wanted,rtol=.008,atol=3e-5)
                        for g in (*data.values(),*output,scratch):g.check()


if __name__ == '__main__':
    unittest.main()
