"""Whole-tile mask proofs and guarded native signed-wrap coverage."""
from contextlib import ExitStack, nullcontext
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, Kernel, arange, input_tensor, load, load_block, store_block
from aks.access_analysis import IndexIncrementAnalysis
from aks.assertions import after, assertion
from aks.ir import as_tensor
from aks.lowering import Lowerer
from aks import packed_tile_mask as policy


def previous():
    return patch.object(policy, 'row_values', return_value=None)


def driver(materialized=None, region_values=None):
    value = SimpleNamespace(materialized=materialized or {}, region_values=region_values or {})
    value.completed_capture_effect = lambda token: Lowerer.completed_capture_effect(value, token)
    return value


class GuardMaskTests(unittest.TestCase):
    def test_private_scalar_and_static_indices_are_total(self):
        start = input_tensor('start', (), 'i32')
        index = start + arange(32)
        mask = (index >= 0) & (index < 100)
        self.assertFalse(policy.total_mask(driver(), mask))
        self.assertTrue(policy.total_mask(driver(materialized={start: (0, 'i32')}), mask))
        self.assertTrue(policy.total_mask(driver(region_values={start: object()}), mask))

    def test_readable_facts_are_limited_to_integer_scalar_inputs(self):
        start = input_tensor('start', (), 'i32')
        values = input_tensor('values', (1,), 'i32')
        floating = input_tensor('floating', (), 'f32')
        index = start + arange(32)
        self.assertFalse(policy.total_mask(driver(), index))
        self.assertTrue(policy.total_mask(driver(), index, readable_scalars=(start,)))
        self.assertFalse(policy.total_mask(driver(), values, readable_scalars=(values,)))
        self.assertFalse(policy.total_mask(driver(), floating > 0, readable_scalars=(floating,)))
        token = assertion(as_tensor(0, 'i32'), as_tensor(False, 'bool'), 'guard', 'mask')
        self.assertFalse(policy.total_mask(driver(), after(token, index),
                                          readable_scalars=(start,)))

    def test_pending_assertions_remain_barriers(self):
        token = assertion(as_tensor(0, 'i32'), as_tensor(False, 'bool'), 'guard', 'mask')
        mask = after(token, arange(32) < 10)
        self.assertFalse(policy.total_mask(driver(), mask))
        self.assertTrue(policy.total_mask(driver(region_values={token: object()}), mask))

    def test_tensor_reads_and_float_computation_remain_barriers(self):
        tensor = input_tensor('tensor', (32,), 'bool')
        self.assertFalse(policy.total_mask(driver(materialized={tensor: (0, 'i32')}), tensor))
        floating = input_tensor('floating', (), 'f32')
        self.assertFalse(policy.total_mask(driver(materialized={floating: (0, 'f32')}), floating > 0))


class EndpointProofTests(unittest.TestCase):
    def test_whole_tile_implication_with_signed_wrap(self):
        index = arange(32)
        start = input_tensor('start', (), 'i32')
        accepted = rejected_wrap = 0
        for lanes in (4, 8, 16):
            for step in (-32769, -17, -1, 0, 1, 13, 32769):
                left = index*step + start
                right = index*(-step) + 7
                masks = (left < right, left >= right, left.eq(right),
                         (left > -1000000) & (left < 1000000),
                         (left < 2147483647) & (right > -2147483648))
                for mask in masks:
                    proof = policy.convex_operands(IndexIncrementAnalysis(), mask, 0, lanes)
                    self.assertIsNotNone(proof)
                    graph = Kernel('endpoint_values', (mask, *(node for node, _ in proof)))
                    for origin in (-2147483648, -2147483647, -2147483600, -100, -1,
                                   0, 1, 100, 2147483600, 2147483646, 2147483647):
                        values = graph.interpret(start=np.array(origin, 'i4'))
                        truth = np.asarray(values[0])
                        for first in range(33-lanes):
                            last = first+lanes-1
                            endpoints = bool(truth[first] and truth[last])
                            no_wrap = all(int(array[last])-int(array[first]) == delta
                                          for array, (_, delta) in zip(values[1:], proof))
                            if endpoints and no_wrap:
                                accepted += 1
                                self.assertTrue(truth[first:last+1].all())
                            if endpoints and not no_wrap:
                                rejected_wrap += 1
        self.assertGreater(accepted, 100)
        self.assertGreater(rejected_wrap, 0)

    def test_disconnected_masks_and_coordinate_remaps_rejected(self):
        index = arange(32)
        masks = ((index < 5) | (index > 20), index.ne(10),
                 (index < 20).reshape(32, 1),
                 (arange(32).reshape(32, 1).broadcast_to(32, 32) < 20).T)
        for mask in masks:
            axis = 1 if mask.op == 'transpose' else 0
            self.assertIsNone(policy.convex_operands(IndexIncrementAnalysis(), mask, axis, 16))

    def test_large_modular_steps_rejected(self):
        index = arange(32)
        for step in (2**30, -(2**30), 2**29):
            self.assertIsNone(policy.convex_operands(IndexIncrementAnalysis(), index*step < 0, 0, 16))

    def test_broadcast_invariance_and_both_varying_operands(self):
        index = arange(32).reshape(32, 1)
        other = arange(64).reshape(1, 64)
        mask = (index < 20) & (other > 0)
        proof = policy.convex_operands(IndexIncrementAnalysis(), mask, 0, 16)
        self.assertEqual([delta for _, delta in proof], [15])
        proof = policy.convex_operands(IndexIncrementAnalysis(), index*2 < index+10, 0, 16)
        self.assertEqual(sorted(delta for _, delta in proof), [15, 30])


def wrapped_product(a: Buffer, b: Buffer, out: Buffer, origin, count):
    for i in range(count):
        rows = arange(a.shape[0]).reshape(a.shape[0], 1)
        columns = arange(a.shape[1]).reshape(1, a.shape[1])
        index = rows*13+origin
        left = load(a, rows*a.shape[1]+columns, mask=(index < 2147483647) & (index > -2147483648))
        right = load_block(b, (0, 0), b.shape)
        store_block(out, (0, 0), left @ right)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class EndpointNativeTests(unittest.TestCase):
    def test_wrap_tail_and_mutable_scalar(self):
        from aks import bfloat16_dtype, jit
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'endpoint-cache')
        rng = np.random.default_rng(251004)
        for backend in ('llvm', 'c'):
            for m, k in ((32, 64), (19, 33)):
                a = guarded_copy(rng.normal(0, .1, (m, k)).astype(bfloat16_dtype()))
                b = guarded_copy(rng.normal(0, .1, (k, 19)).astype(bfloat16_dtype()))
                origin, count = np.array(0, 'i4'), np.array(1, 'i4')
                with ExitStack() as stack:
                    calls, outputs = [], []
                    for enabled in (False, True):
                        out = guarded_empty((m, 19), 'f4')
                        with nullcontext() if enabled else previous():
                            entry = stack.enter_context(jit(wrapped_product, compiler=compiler, backend=backend))
                            call = stack.enter_context(entry.prepare(a.array, b.array, out.array, origin, count))
                        calls.append(call)
                        outputs.append(out)
                    for start in (-2147483648, -2147483647, 0, 2147483647-13,
                                  2147483647-13*15, 2147483647-13*16, 2147483647):
                        origin[...] = start
                        for call in calls:
                            call()
                        np.testing.assert_array_equal(outputs[0].array, outputs[1].array)
                        indices = ((np.arange(m, dtype='i8')*13+start+2**31) % 2**32)-2**31
                        active = (indices < 2147483647) & (indices > -2147483648)
                        reference = np.where(active[:, None], a.array.astype('f8'), 0) @ b.array.astype('f8')
                        np.testing.assert_allclose(outputs[1].array, reference, rtol=.005, atol=2e-5)
                        for allocation in (a, b, *outputs):
                            allocation.check()
