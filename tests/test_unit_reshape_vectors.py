"""Unit-dimension views preserve vector axes through transpose and broadcast."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Buffer, Kernel, Schedule, input_tensor, load_block, store_block
from aks.sve_reduction import SVEReductionLowerer, unit_reshape_axes
from test_auto_schedule import TARGET
from test_region_sme import walk


def transposed_snapshot(a: Buffer, output: Buffer):
    value = load_block(a, (0, 0, 0), (1, 19, 35))
    store_block(output, (0, 0), value.reshape(19, 35).T)


class UnitReshapeVectorTests(unittest.TestCase):
    def test_axes(self):
        self.assertEqual(unit_reshape_axes((1, 19, 35), (19, 35)), {1: 0, 2: 1})
        self.assertEqual(unit_reshape_axes((19, 35), (19, 1, 35, 1)), {0: 0, 1: 2})
        self.assertEqual(unit_reshape_axes((), (1, 1)), {})
        self.assertIsNone(unit_reshape_axes((5, 7), (7, 5)))
        self.assertIsNone(unit_reshape_axes((5, 7), (35,)))

    def test_transposed_and_broadcast_views_do_not_scalarize(self):
        for dtype in ('f32', 'bf16', 'f16', 'i32'):
            x = input_tensor('x', (1, 19, 35), dtype)
            for value in (x.reshape(19, 35).T, x.reshape(19, 1, 35),
                          x.reshape(19, 35, 1)):
                schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
                lowerer = SVEReductionLowerer(Kernel('view', value), schedule, TARGET)
                body = []
                indices = tuple(lowerer.const(body, 0) for _ in value.shape)
                pg = lowerer.emit(body, 'arm_predicate', 'vpred', lowerer.const(body, 16))
                lowerer.vector_expression(value, indices, 0, pg, body, {})
                self.assertFalse(any(i.op == 'reduce' for i in walk(body)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeUnitReshapeTests(unittest.TestCase):
    def test_transpose_snapshot_tails_both_backends(self):
        import numpy as np
        from aks import jit, bfloat16_dtype
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'unit-views')
        for backend in ('c', 'llvm'):
            for dtype in ('f4', 'f2', 'i4', bfloat16_dtype()):
                values = np.arange(19*35).reshape(1, 19, 35).astype(dtype)
                output = np.empty((35, 19), dtype=dtype)
                with jit(transposed_snapshot, backend=backend, compiler=compiler) as entry:
                    with entry.prepare(values, output) as call:
                        for factor in (1, -1):
                            values[...] *= factor
                            call()
                            np.testing.assert_array_equal(output, values[0].T)


if __name__ == '__main__':
    unittest.main()
