"""Proven private matrix slices retain their backing storage without a fallback copy."""
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, arange, for_loop, gather, input_tensor, jit, TensorType
from aks.region_sme import lower_region_sme
from aks.vector_phases import walk
from test_auto_schedule import TARGET, offline_compiler


def recurrence(values, count, precision='f32', transpose=False):
    state = values
    for iteration in range(count):
        left = state[0]
        right = state[1]
        if transpose:
            left = left.T
        product = left.cast(precision) @ right.cast(precision)
        state = state.updated(0, product * .015625 + state[0] * .25)
    return state


def graph(offset=0, dtype='f32', rows=17, reduction=19):
    size = rows * reduction
    values = input_tensor('values', (4, rows, reduction))
    count = input_tensor('count', (), 'i32')
    def step(iteration, state, start=None):
        positions = arange(size) + (offset if start is None else start)
        left = gather(state.reshape(4 * size), positions, other=.125).reshape(rows, reduction)
        right = gather(state.reshape(4 * size), positions + size, other=-.125).reshape(reduction, rows)
        product = left.cast(dtype) @ right.cast(dtype)
        return state * .25 + product.sum().sum() * .00001
    return Kernel('bounded_private_matrix', for_loop(count, values, step,
                  captures=() if isinstance(offset, int) else (offset,)))


class PrivateViewBoundsTests(unittest.TestCase):
    def test_static_affine_views_preserve_origin_and_contiguity(self):
        from aks.private_matrix_view import plan
        from test_private_matrix_view import context
        source = input_tensor('source', (4, 17, 19))
        for view, offset, shape, transposed in (
                (source[0], 0, (17, 19), False),
                (source[-1].T, 969, (17, 19), True),
                (source[1, 2:5, :], 361, (3, 19), False)):
            selected = plan(context(view, source), view)
            self.assertIs(selected.source, source)
            self.assertEqual((selected.offset, selected.shape, selected.transposed),
                             (offset, shape, transposed))
        for view in (source[0, :, 1:-1], source[0, ::-1, :], source[0, ::2, :]):
            self.assertIsNone(plan(context(view, source), view))

    def test_reshape_tracks_storage_origin_and_rejects_reordering(self):
        from aks.private_matrix_view import plan
        from test_private_matrix_view import context
        source = input_tensor('source', (4, 17, 19))
        flat = input_tensor('flat', (1292,))
        for storage, view, offset in (
                (flat, flat.reshape(4, 17, 19)[2], 646),
                (source, source[1:3].reshape(2, 17, 19)[1], 646),
                (source, source.reshape(4, 1, 17, 19)[:, 0][2], 646)):
            selected = plan(context(view, storage), view)
            self.assertIs(selected.source, storage)
            self.assertEqual((selected.offset, selected.shape), (offset, (17, 19)))
            lowerer = context(view, storage)
            lowerer.filling_materialized.add(storage)
            self.assertIsNone(plan(lowerer, view))
        view = source.transpose(0, 2, 1).reshape(4, 17, 19)[0]
        self.assertIsNone(plan(context(view, source), view))

    def test_proof_reaches_allocations_and_generated_code(self):
        for dtype in ('f32', 'f16', 'bf16'):
            kernel = graph(dtype=dtype)
            schedule = Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                                bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
            with patch('aks.private_matrix_view.in_bounds', return_value=False):
                old = lower_region_sme(kernel, schedule, TARGET)
            new = lower_region_sme(kernel, schedule, TARGET)
            instructions = tuple(walk(new.body))
            self.assertTrue(any(ins.attrs.get('private_slice_proven') for ins in instructions))
            self.assertFalse(any(ins.attrs.get('private_slice_fallback') for ins in instructions))
            self.assertLess(new.workspace_bytes, old.workspace_bytes)

    def test_unknown_negative_outside_and_overflow_keep_fallback(self):
        for offset in (-1, 3 * 17 * 19 + 1, 2147483640, input_tensor('offset', (), 'i32')):
            kernel = graph(offset)
            schedule = Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True)
            program = lower_region_sme(kernel, schedule, TARGET)
            self.assertTrue(any(ins.attrs.get('private_slice_fallback') for ins in walk(program.body)))
            if not isinstance(offset, int) or offset == 2147483640:
                self.assertFalse(any(ins.attrs.get('private_slice_proven') for ins in walk(program.body)))

    def test_ordinary_source_loop_uses_proof_for_both_backends(self):
        compiler = offline_compiler()
        for backend in ('c', 'llvm'):
            for precision in ('f32', 'f16', 'bf16'):
                for transpose in (False, True):
                    with jit(recurrence, compiler=compiler, target=TARGET, backend=backend) as entry:
                        bound, _, _ = entry._bind_artifact((TensorType((3, 17, 17)),
                            TensorType((), 'i32')), dict(precision=precision, transpose=transpose))
                        kernel, _ = entry._trace_bound(bound)
                        with patch('aks.private_matrix_view.in_bounds', return_value=False), \
                             patch('aks.private_matrix_view._static_view', return_value=None):
                            old = compiler.plan(kernel, target=TARGET, backend=backend)
                        new = compiler.plan(kernel, target=TARGET, backend=backend)
                        self.assertLess(new['workspace_bytes'], old['workspace_bytes'])
                        self.assertNotEqual(new['source_sha256'], old['source_sha256'])
