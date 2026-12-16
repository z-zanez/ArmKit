"""Packed-consumer legality includes both orientations and padded tails."""
import math
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Kernel, input_tensor
from aks.consumer_reduction import packed_consumers
from aks.region_operands import operand_consumers


def driver_for(graph):
    def child_for(product):
        a,b = product.args
        groups = (a.shape[1]+1)//2
        schedule = SimpleNamespace(cache_block=False,panel_rows=0,panel_columns=0,direct_rhs=False,
                                   packed_layout='panel-major',tile=(16,64,32))
        child = SimpleNamespace(group_width=2,groups=groups,lanes=16,schedule=schedule,
                                a_bytes=math.ceil(a.shape[0]/16)*groups*64,
                                b_bytes=math.ceil(b.shape[1]/16)*groups*64)
        return child,None,None
    return SimpleNamespace(packed_read_operands={},resident_matrices={},
        target=SimpleNamespace(sme_bits=512,sve_bits=512),packing_outputs=set(graph.outputs),
        packing_consumers=operand_consumers(graph.nodes),packing_once=set(),
        completed_capture_effect=lambda _:False,packed_child=child_for)


class ConsumerReductionTests(unittest.TestCase):
    def fixture(self,length,width,side):
        p = input_tensor('x',(length,width)).exp()
        rounded = p.cast('bf16')
        total = p.sum(0,keepdims=True,order='ordered')
        if side==0:
            operand = rounded.T
            product = operand @ input_tensor('w',(length,19),'bf16')
        else:
            operand = rounded
            product = input_tensor('w',(19,length),'bf16') @ operand
        return p,operand,total,product

    def test_both_sides_and_tail_storage(self):
        for length,width in ((3,7),(33,17),(64,32)):
            for side in (0,1):
                p,operand,total,product = self.fixture(length,width,side)
                graph = Kernel('arbitrary',(total,product))
                plans = packed_consumers(driver_for(graph),(total,),p)
                self.assertIsNotNone(plans)
                self.assertIs(plans[0][0],operand)
                self.assertEqual(plans[0][2],side)
                self.assertEqual(plans[0][3][-1],math.ceil(width/16)*math.ceil(length/2)*64)

    def test_public_or_additional_uses_are_rejected(self):
        p,operand,total,product = self.fixture(33,17,0)
        for extra in (p,p+1,operand,p.cast('f16')):
            graph = Kernel('escape',(total,product,extra))
            self.assertIsNone(packed_consumers(driver_for(graph),(total,),p))

    def test_incompatible_consumption_and_capabilities(self):
        p,operand,total,product = self.fixture(33,17,0)
        graph = Kernel('guards',(total,product))
        for field,value in (('packing_once',{operand}),('packed_read_operands',{operand:0}),
                            ('resident_matrices',{product:1}),('target',SimpleNamespace(sme_bits=512,sve_bits=256))):
            driver = driver_for(graph)
            setattr(driver,field,value)
            self.assertIsNone(packed_consumers(driver,(total,),p))
        wrong = p.cast('bf16') @ input_tensor('w',(17,19),'bf16')
        graph = Kernel('wrong_axis',(total,wrong))
        self.assertIsNone(packed_consumers(driver_for(graph),(total,),p))

    def test_reordering_requires_the_matching_matrix_axis(self):
        from aks.consumer_materialization import consumer_groups
        for side in (0,1):
            p,operand,total,product = self.fixture(33,17,side)
            groups = ((product,), (total,))
            self.assertEqual(consumer_groups(groups,{p},{}),tuple(reversed(groups)))
        incompatible = p.cast('bf16') @ input_tensor('other',(17,19),'bf16')
        groups = ((incompatible,), (total,))
        self.assertEqual(consumer_groups(groups,{p},{}),groups)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeConsumerReductionTests(unittest.TestCase):
    def test_column_recurrences_layouts_rounding_and_tails(self):
        import numpy as np
        from aks import Schedule, for_loop
        from aks import consumer_reduction
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty

        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'consumer-reduction'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(271063)
        for backend in ('llvm', 'c'):
            for dtype in ('bf16', 'f16'):
                for side, rows, width in ((0, 33, 17), (1, 7, 3)):
                    with self.subTest(backend=backend, dtype=dtype, side=side):
                        x = input_tensor('x', (rows, width))
                        w = input_tensor('w', (rows, rows), dtype)
                        count = input_tensor('count', (), 'i32')

                        def body(i, state, w):
                            p = (state * .01).exp()
                            total = p.sum(0, keepdims=True, order='ordered')
                            product = (p.cast(dtype).T @ w).T if side == 0 else w @ p.cast(dtype)
                            return product * .1 + total * .001

                        graph = Kernel('column_recurrence', for_loop(count, x, body, captures=(w,)))
                        schedule = Schedule(matrix_engine='sme', tile=(16, 64, 32),
                            workspace_reuse=True, state_rotation=True,
                            bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                        pair = []
                        for active in (False, True):
                            with patch.object(consumer_reduction, '_lower', wraps=consumer_reduction._lower) as emitted:
                                with nullcontext() if active else patch.object(consumer_reduction, 'lower_packed_consumer', return_value=None):
                                    pair.append(compiler.build(graph, backend=backend, schedule=schedule))
                                if active:
                                    self.assertTrue(emitted.called)
                        data = dict(x=guarded_copy(np.zeros(x.shape, 'f4')),
                                    w=guarded_copy(np.zeros(w.shape, w.dtype.numpy_name)),
                                    count=guarded_copy(np.array(0, 'i4')))
                        outputs = [guarded_empty(x.shape, 'f4') for _ in pair]
                        work = [guarded_empty((e.workspace_bytes,), 'u1') for e in pair]
                        calls = [e.prepare(**{k: v.array for k, v in data.items()},
                                           outputs=(out.array,), workspace=scratch.array)
                                 for e, out, scratch in zip(pair, outputs, work)]
                        for trips in (0, 1, 3):
                            data['count'].array[...] = trips
                            data['x'].array[...] = rng.normal(0, .3, x.shape)
                            data['w'].array[...] = rng.normal(0, .02, w.shape)
                            for call in calls:
                                call()
                            np.testing.assert_array_equal(outputs[0].array.view('u4'), outputs[1].array.view('u4'))
                            expected = graph.interpret(**{k: v.array for k, v in data.items()})[0]
                            np.testing.assert_allclose(outputs[1].array, expected, rtol=.005, atol=3e-5)
                            for allocation in (*data.values(), *outputs, *work):
                                allocation.check()
                        print('COLUMN_PACK_PASS', backend, dtype, side, rows, width, flush=True)


if __name__ == '__main__':
    unittest.main()
