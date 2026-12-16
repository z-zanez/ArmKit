"""Private orientation requires closed half-format consumers and stable types."""
import unittest
import numpy as np

from aks import Kernel, for_loop, input_tensor
from aks.reduction_layout import orient_reduction_planes


class ReductionLayoutTests(unittest.TestCase):
    def graph(self, rows, width, dtype='bf16', side=0, bias_shape=None):
        a, b = input_tensor('a', (rows, 11)), input_tensor('b', (11, width))
        scores = a @ b
        if bias_shape is not None:
            scores = scores + input_tensor('bias', bias_shape)
        p = (scores - scores.max(1, keepdims=True)).exp()
        total = p.sum(1, keepdims=True, order='ordered')
        operand = p.cast(dtype)
        w = input_tensor('w', (width, width), dtype)
        product = operand @ w if side == 0 else (w @ operand.T).T
        return Kernel('private_plane', product + total*.001), p

    def check(self, graph):
        before = graph.to_json()
        result = orient_reduction_planes(graph)
        self.assertNotEqual(result.to_json(), before)
        self.assertEqual(graph.to_json(), before)
        self.assertEqual(orient_reduction_planes(result).to_json(), result.to_json())
        self.assertEqual(Kernel.from_json(result.to_json()).to_json(), result.to_json())
        self.assertEqual([n.type for n in graph.outputs], [n.type for n in result.outputs])
        rng = np.random.default_rng(271059)
        arrays = {n.attr('name'): rng.normal(0,.1,n.shape).astype(n.dtype.numpy_name) for n in graph.inputs}
        for expected, actual in zip(graph.interpret(**arrays),result.interpret(**arrays)):
            np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=2e-6)
        return result

    def test_broadcasts_dtypes_sides_and_tails(self):
        for rows,width in ((7,3),(17,17),(32,64)):
            for shape in (None,(),(width,),(1,width),(rows,1),(rows,width)):
                for dtype in ('bf16','f16','f32'):
                    for side in (0,1):
                        graph,_ = self.graph(rows,width,dtype,side,shape)
                        result = self.check(graph)
                        self.assertTrue(all(n.attr('axis')==0 for n in result.nodes if n.op in {'max','sum'}))

    def test_public_and_unpacked_boundaries_remain_unchanged(self):
        graph,p = self.graph(17,33)
        public = Kernel('public',(graph.outputs[0],p))
        self.assertIs(orient_reduction_planes(public),public)
        a,b = input_tensor('a',(17,11)), input_tensor('b',(11,33))
        value = a @ b
        for outputs in ((value.sum(1),), (value,value.sum(1)),(value.sum(0),value.sum(1))):
            plain = Kernel('plain',outputs)
            self.assertIs(orient_reduction_planes(plain),plain)

    def test_loop_state_capture_and_sources_survive(self):
        x = input_tensor('x',(17,33))
        w = input_tensor('w',(33,33),'bf16')
        def body(i,state,w):
            scores=state.cast('bf16') @ w
            p=(scores-scores.max(1,keepdims=True)).exp()
            return p.cast('bf16') @ w + p.sum(1,keepdims=True)*.001
        self.check(Kernel('loop',for_loop(2,x,body,captures=(w,))))


if __name__ == '__main__':
    unittest.main()
