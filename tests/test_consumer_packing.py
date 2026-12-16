"""Private half-format snapshots preserve reduction and matrix contracts."""
from contextlib import nullcontext
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, for_loop, input_tensor
from aks.consumer_packing import select_operands
from aks.region_operands import operand_consumers


def recurrence(dtype, rows, width, *, extra=False, ordered=False):
    x = input_tensor('x', (rows, width))
    weight = input_tensor('weight', (width, width), dtype)
    trips = input_tensor('trips', (), 'i32')
    def body(i, state, matrix):
        p = (state * .01).exp()
        total = p.sum(1, keepdims=True, order='ordered' if ordered else 'reassociated')
        out = p.cast(dtype) @ matrix + total * .001
        return out + p * .001 if extra else out
    return Kernel('compact_recurrence', for_loop(trips, x, body, captures=(weight,)))


class ConsumerPackingTests(unittest.TestCase):
    def test_selects_only_private_complete_row_uses(self):
        for rows, width in ((16,16), (32,48), (48,80), (17,33), (1,2), (7,18), (17,34), (32,30), (17,1)):
            p = input_tensor('x', (rows,width)).exp()
            operand = p.cast('bf16')
            product = operand @ input_tensor('b', (width,32), 'bf16')
            total = p.sum(1,keepdims=True)
            graph = Kernel('selection', (product,total))
            driver = SimpleNamespace(compact_operands={}, resident_matrices={}, packing_outputs=set(graph.outputs),
                target=SimpleNamespace(sve_bits=512,sme_bits=512), lanes=16,
                packing_consumers=operand_consumers(graph.nodes), packing_once=set(), packed_read_operands={},
                completed_capture_effect=lambda _:False)
            self.assertEqual(select_operands(driver,(total,),p), (operand,) if width >= 2 else None)
            self.assertIsNone(select_operands(driver, (total,), p, excluded={operand}))
            self.assertIsNone(select_operands(driver, (total,), p, excluded={p}))
            for field, value in (('packing_once',{operand}), ('packed_read_operands',{operand:0}),
                                 ('resident_matrices',{product:object()}), ('packing_outputs',{p})):
                previous = getattr(driver,field)
                setattr(driver,field,value)
                self.assertIsNone(select_operands(driver,(total,),p))
                setattr(driver,field,previous)
            extra = Kernel('extra_use',(product,total,p+p))
            driver.packing_consumers = operand_consumers(extra.nodes)
            self.assertIsNone(select_operands(driver,(total,),p))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeConsumerPackingTests(unittest.TestCase):
    def test_fresh_loops_paired_references_guards_and_exports(self):
        import numpy as np
        from aks import bfloat16_dtype, export_bundle, OperatorBundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'consumer-packing'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(2026102507)
        for backend in ('llvm','c'):
            for dtype in ('bf16','f16'):
                for rows,width,extra,ordered in ((16,16,False,False), (32,48,False,True),
                        (48,80,False,False), (64,128,False,True), (128,48,False,True),
                        (17,33,False,False), (32,64,True,False)):
                    with self.subTest(backend=backend,dtype=dtype,shape=(rows,width),extra=extra):
                        graph = recurrence(dtype,rows,width,extra=extra,ordered=ordered)
                        schedule = Schedule(matrix_engine='sme',bf16_mode='sme-standard' if dtype=='bf16' else 'strict',
                                            workspace_reuse=True,state_rotation=True)
                        pair = []
                        for active in (False,True):
                            with nullcontext() if active else patch('aks.consumer_packing.select_operands',return_value=None):
                                executable = compiler.build(graph,backend=backend,schedule=schedule)
                            if active:
                                directory = root / f'{backend}-{dtype}-{rows}-{width}-{extra}'
                                export_bundle(executable,directory)
                                executable = OperatorBundle(directory).load()
                            pair.append(executable)
                        half = bfloat16_dtype() if dtype=='bf16' else 'f2'
                        x = guarded_copy(np.zeros((rows,width),'f4'))
                        weight = guarded_copy(np.zeros((width,width),half))
                        trips = guarded_copy(np.array(0,'i4'))
                        outputs = [guarded_empty(x.array.shape,'f4') for _ in pair]
                        scratch = [guarded_empty((e.workspace_bytes,),'u1') for e in pair]
                        calls = [e.prepare(x=x.array,weight=weight.array,trips=trips.array,
                                          outputs=(out.array,),workspace=work.array)
                                 for e,out,work in zip(pair,outputs,scratch)]
                        for count in (-1,0,1,3):
                            trips.array[...] = count
                            x.array[...] = rng.normal(0,.2,x.array.shape)
                            weight.array[...] = rng.normal(0,.01,weight.array.shape)
                            for call in calls:
                                call()
                            np.testing.assert_array_equal(outputs[0].array,outputs[1].array)
                            expected = x.array.astype('f8')
                            for _ in range(count):
                                p = np.exp(expected*.01)
                                expected = p.astype(half).astype('f8') @ weight.array.astype('f8') + p.sum(1,keepdims=True)*.001
                                if extra:
                                    expected += p*.001
                                expected = expected.astype('f4').astype('f8')
                            error = np.linalg.norm(outputs[1].array-expected)/max(np.linalg.norm(expected),1e-30)
                            self.assertLess(error,.005)
                            for allocation in (x,weight,trips,*outputs,*scratch):
                                allocation.check()
                        self.assertLessEqual(pair[1].workspace_bytes,pair[0].workspace_bytes)
                        print('COMPACT_PAIR_PASS',backend,dtype,rows,width,extra,flush=True)


if __name__ == '__main__':
    unittest.main()
