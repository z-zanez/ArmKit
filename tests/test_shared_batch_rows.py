"""Bounded shared-right packing preserves graph effects and row boundaries."""
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Buffer, Kernel, input_tensor, load_block, store_block
from aks.shared_batch_rows import group_count
from test_auto_schedule import TARGET


def driver(target=TARGET):
    return SimpleNamespace(lanes=target.sve_bits // 32, target=target,
        row_epilogue=None, resident_matrices={}, packed_read_operands={})


def source(a: Buffer, b: Buffer, output: Buffer, count, limit, enabled):
    if enabled:
        value = load_block(output, (0, 0, 0), output.shape)
        remaining = count
        while remaining > 0:
            assert remaining <= limit, 'shared rows'
            left = load_block(a, (0, 0, 0), a.shape)
            right = load_block(b, (0, 0, 0), b.shape)
            store_block(a, (0, 0, 0), left * 0)
            value = value + (left * .5 + .1).cast('bf16') @ (right * .25).cast('bf16')
            remaining = remaining - 1
        store_block(output, (0, 0, 0), value)


class SharedBatchRowTests(unittest.TestCase):
    def test_alignment_broadcast_and_bounded_storage(self):
        for sve, sme in ((128, 512), (512, 128), (512, 512)):
            d = driver(replace(TARGET, sve_bits=sve, sme_bits=sme))
            width, capacity = min(sve, sme) // 32, 4 * sme // 32
            for m in (width, 2 * width, 3 * width, capacity, capacity + width):
                for batches in (2, 3, 5, 6, 12, 64, 4096):
                    a = input_tensor('a', (batches, m, 17), 'bf16')
                    b = input_tensor('b', (1, 17, 19), 'bf16')
                    count = group_count(d, a @ b)
                    self.assertEqual(batches % count, 0)
                    if count > 1:
                        self.assertLessEqual(count * m, capacity)
                    if m >= capacity:
                        self.assertEqual(count, 1)
            for a_shape, b_shape in (((4, width+1, 17), (17, 19)),
                                    ((4, width, 17), (4, 17, 19)),
                                    ((1, width, 17), (4, 17, 19)),
                                    ((2, 1, width, 17), (1, 3, 17, 19)),
                                    ((0, width, 17), (17, 19)),
                                    ((4, 0, 17), (17, 19)),
                                    ((4, width, 0), (0, 19))):
                product = input_tensor('a', a_shape, 'bf16') @ input_tensor('b', b_shape, 'bf16')
                self.assertEqual(group_count(d, product), 1)

    def test_representation_and_precision_boundaries(self):
        a = input_tensor('a', (4, 16, 17), 'bf16')
        b = input_tensor('b', (17, 19), 'bf16')
        product = a @ b
        self.assertEqual(group_count(driver(), product), 4)
        for field, value in (('row_epilogue', object()),
                             ('resident_matrices', {product: object()}),
                             ('packed_read_operands', {a: 0})):
            d = driver()
            setattr(d, field, value)
            self.assertEqual(group_count(d, product), 1)
        self.assertEqual(group_count(driver(), a.cast('f32') @ b.cast('f32')), 1)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 compute job required')
class NativeSharedBatchRowTests(unittest.TestCase):
    def test_snapshot_effects_and_failure_prefix(self):
        import numpy as np
        from aks import jit
        from aks.runtime import Compiler
        from aks.testing import guarded_copy
        from aks.shared_batch_rows import lower
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'shared-batch-source')
        rng = np.random.default_rng(25341)
        for backend in ('llvm', 'c'):
            with ExitStack() as stack:
                calls, buffers, selected = [], [], []
                count, limit, enabled = np.array(3, 'i4'), np.array(3, 'i4'), np.array(True, '?')
                def traced(d, node):
                    result = lower(d, node)
                    selected.append(result is not None)
                    return result
                for active in (False, True):
                    arrays = [guarded_copy(np.zeros(shape, 'f4'))
                              for shape in ((4, 16, 17), (1, 17, 19), (4, 16, 19))]
                    with patch('aks.shared_batch_rows.lower', side_effect=traced) if active else \
                            patch('aks.shared_batch_rows.lower', return_value=None):
                        entry = stack.enter_context(jit(source, compiler=compiler, backend=backend))
                        call = stack.enter_context(entry.prepare(*(x.array for x in arrays), count, limit, enabled))
                    calls.append(call)
                    buffers.append(arrays)
                self.assertTrue(any(selected), 'source candidate not selected')
                for active, steps, bound in ((True, 3, 3), (True, 1, 1), (True, 0, 3),
                                              (True, -1, 3), (True, 3, 2), (False, 3, 3)):
                    enabled[...], count[...], limit[...] = active, steps, bound
                    initial = [rng.normal(0, .03, x.array.shape).astype('f4') for x in buffers[0]]
                    for arrays, call in zip(buffers, calls):
                        for target, value in zip(arrays, initial): target.array[...] = value
                        if active and steps > bound:
                            with self.assertRaises(Exception): call()
                        else:
                            call()
                        for item in arrays: item.check()
                    for old, new in zip(*buffers):
                        np.testing.assert_array_equal(old.array, new.array)
                    if not active or steps <= 0 or steps > bound:
                        for value, expected in zip(buffers[1], initial):
                            np.testing.assert_array_equal(value.array, expected)


if __name__ == '__main__':
    unittest.main()
