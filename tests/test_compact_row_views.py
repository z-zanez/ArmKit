"""Dense half storage survives regrouping the leading axes of a producer."""
from contextlib import nullcontext
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, for_loop, input_tensor
from aks.consumer_packing import _same_rows, select_operands
from aks.region_operands import operand_consumers


def recurrence(dtype, shape, *, ordered=False, extra=False):
    x = input_tensor('x', shape)
    weight = input_tensor('weight', (shape[-1], shape[-1]), dtype)
    trips = input_tensor('trips', (), 'i32')

    def body(i, state, matrix):
        values = (state * .01).exp()
        total = values.sum(len(shape)-1, keepdims=True, order='ordered' if ordered else 'reassociated')
        operand = values.cast(dtype).reshape(-1, shape[-1])
        out = (operand @ matrix).reshape(shape) + total * .001
        return out + values * .001 if extra else out

    return Kernel('compact_row_recurrence', for_loop(trips, x, body, captures=(weight,)))


class CompactRowViewTests(unittest.TestCase):
    def test_row_identity_and_private_uses(self):
        self.assertTrue(_same_rows((2, 16, 32), (32, 32)))
        self.assertFalse(_same_rows((2, 16, 32), (16, 64)))
        self.assertFalse(_same_rows((2, 0, 32), (0, 32)))
        for shape in ((2, 16, 32), (2, 3, 16, 48), (2, 17, 33)):
            values = input_tensor('x', shape).exp()
            half = values.cast('bf16')
            operand = half.reshape(-1, shape[-1])
            product = operand @ input_tensor('b', (shape[-1], 32), 'bf16')
            total = values.sum(len(shape)-1, keepdims=True)
            graph = Kernel('selection', (product, total))
            driver = SimpleNamespace(compact_operands={}, resident_matrices={}, packing_outputs=set(graph.outputs),
                target=SimpleNamespace(sve_bits=512, sme_bits=512), lanes=16,
                packing_consumers=operand_consumers(graph.nodes), packing_once=set(), packed_read_operands={},
                completed_capture_effect=lambda _: False)
            self.assertEqual(select_operands(driver, (total,), values), None if shape[-1] == 33 else (operand,))
            self.assertIsNone(select_operands(driver, (total,), values, excluded={half}))
            driver.packing_outputs.add(half)
            self.assertIsNone(select_operands(driver, (total,), values))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeCompactRowViewTests(unittest.TestCase):
    def test_fresh_rows_reference_and_export(self):
        import numpy as np
        from aks import bfloat16_dtype, export_bundle, OperatorBundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'compact-row-views'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(26102693)
        for backend in ('llvm', 'c'):
            for dtype in ('bf16', 'f16'):
                for shape, ordered, extra in (((2, 16, 32), False, False), ((2, 3, 16, 48), True, False),
                                              ((2, 17, 33), False, False), ((2, 16, 32), False, True)):
                    graph = recurrence(dtype, shape, ordered=ordered, extra=extra)
                    schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard' if dtype == 'bf16' else 'strict',
                                        workspace_reuse=True, state_rotation=True)
                    pair = []
                    for enabled in (False, True):
                        with nullcontext() if enabled else patch('aks.consumer_packing.select_operands', return_value=None):
                            executable = compiler.build(graph, backend=backend, schedule=schedule)
                        if enabled:
                            dest = root / f'{backend}-{dtype}-{shape}-{ordered}-{extra}'
                            export_bundle(executable, dest)
                            executable = OperatorBundle(dest).load()
                        pair.append(executable)
                    half = bfloat16_dtype() if dtype == 'bf16' else 'f2'
                    x = guarded_copy(np.zeros(shape, 'f4'))
                    weight = guarded_copy(np.zeros((shape[-1], shape[-1]), half))
                    trips = guarded_copy(np.array(0, 'i4'))
                    outputs = [guarded_empty(shape, 'f4') for _ in pair]
                    scratch = [guarded_empty((e.workspace_bytes,), 'u1') for e in pair]
                    calls = [e.prepare(x=x.array, weight=weight.array, trips=trips.array,
                                      outputs=(out.array,), workspace=work.array)
                             for e, out, work in zip(pair, outputs, scratch)]
                    for count in (-1, 0, 1, 3):
                        trips.array[...] = count
                        x.array[...] = rng.normal(0, .2, shape)
                        weight.array[...] = rng.normal(0, .01, weight.array.shape)
                        for call in calls:
                            call()
                        np.testing.assert_array_equal(outputs[0].array, outputs[1].array)
                        expected = x.array.astype('f8')
                        for _ in range(count):
                            values = np.exp(expected * .01)
                            expected = (values.astype(half).astype('f8') @ weight.array.astype('f8')
                                        + values.sum(-1, keepdims=True) * .001)
                            if extra:
                                expected += values * .001
                            expected = expected.astype('f4').astype('f8')
                        error = np.linalg.norm(outputs[1].array-expected) / max(np.linalg.norm(expected), 1e-30)
                        self.assertLess(error, .005)
                        for allocation in (x, weight, trips, *outputs, *scratch):
                            allocation.check()
                    print('COMPACT_ROW_PASS', backend, dtype, shape, ordered, extra, flush=True)


if __name__ == '__main__':
    unittest.main()
