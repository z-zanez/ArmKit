"""Flat private views and proven distinct lanes retain indexed semantics."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, arange, for_loop, gather, input_tensor, scatter
from aks.sve_reduction import SVEReductionLowerer
from test_auto_schedule import TARGET
from test_region_sme import walk


def fixture(duplicate=False, dtype='f32'):
    initial = input_tensor('x', (4, 16), dtype)
    offset = input_tensor('offset', (), 'i32')
    count = input_tensor('count', (), 'i32')

    def update(i, state, first):
        lane = arange(16) % 4 if duplicate else arange(16)
        indices = lane + first + (i % 4) * 16
        values = gather(state.reshape(64), indices, mask=lane.ne(2), other=0) + 1
        values = (values.reshape(4, 4) * 2 + 1).reshape(16)
        return scatter(state.reshape(64), indices, values, mask=lane.ne(3)).reshape(4, 16)

    return Kernel('indexed_loop_layout', for_loop(count, initial, update, captures=(offset,)))


class IndexedLoopLayoutTests(unittest.TestCase):
    def test_pending_assertion_is_not_recomputed_for_an_origin(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        from aks.private_contiguous import origin
        indexed = after(assertion(as_tensor(0, 'i32'), as_tensor(False, 'bool'),
                                  'pending check', 'private-view'), arange(16))
        lowerer = SVEReductionLowerer(Kernel('effectful_index', indexed),
            Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
        body = []
        self.assertIsNone(origin(lowerer, indexed, (lowerer.const([], 0),), 0, 64, body))
        self.assertEqual(body, [])

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_contiguous_half_bits_match_indexed_path(self):
        import numpy as np
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'contiguous-bits')
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True)
        for dtype, storage in (('f16', 'f2'), ('bf16', bfloat16_dtype())):
            x = input_tensor('x', (65536,), dtype)
            offset = input_tensor('offset', (), 'i32')
            state = for_loop(1, x, lambda i, value: value + 0)
            positions = arange(65536) + offset
            graph = Kernel('contiguous_private_bits', gather(state, positions,
                           mask=(arange(65536) % 7).ne(0), other=-1))
            for backend in ('c', 'llvm'):
                with patch('aks.private_contiguous.origin', return_value=None):
                    previous = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
                current = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
                inputs = guarded_copy(np.arange(65536, dtype='u2').view(storage))
                first = guarded_copy(np.array(0, 'i4'))
                outputs = [guarded_empty((65536,), storage) for _ in range(2)]
                scratch = [guarded_empty(e.workspace_bytes, 'u1') for e in (previous, current)]
                calls = [e.prepare(x=inputs.array, offset=first.array, outputs=(out.array,), workspace=ws.array)
                         for e, out, ws in zip((previous, current), outputs, scratch)]
                for begin in (0, -3, 3, 2147483640):
                    first.array[...] = begin
                    for call in calls:
                        call()
                    np.testing.assert_array_equal(outputs[0].array.view('u2'), outputs[1].array.view('u2'))
                    for guard in (inputs, first, *outputs, *scratch):
                        guard.check()

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_reshaped_gathers_keep_column_stride(self):
        import numpy as np
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'column-gather')
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True)
        for dtype, storage in (('f32', 'f4'), ('i32', 'i4'), ('f16', 'f2'), ('bf16', bfloat16_dtype())):
            x = input_tensor('x', (4, 16), dtype)
            offset = input_tensor('offset', (), 'i32')
            snapshot = for_loop(1, x, lambda i, state: state + 1)
            positions = arange(16) + offset
            output = gather(snapshot.reshape(64), positions, mask=(arange(16) % 3).ne(0), other=-1)
            graph = Kernel('column_gather', output.reshape(4, 4).T)
            for backend in ('c', 'llvm'):
                original_lanes = SVEReductionLowerer.scalar_lanes

                def check_lanes(lowerer, node, *args):
                    if node.dtype.value != 'bool':
                        raise AssertionError('scalarized column data view')
                    return original_lanes(lowerer, node, *args)

                with patch.object(SVEReductionLowerer, 'scalar_lanes', check_lanes):
                    executable = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
                original = guarded_copy(np.arange(64).reshape(4, 16).astype(storage))
                first = guarded_copy(np.array(0, 'i4'))
                result = guarded_empty((4, 4), storage)
                scratch = guarded_empty(executable.workspace_bytes, 'u1')
                call = executable.prepare(x=original.array, offset=first.array,
                                          outputs=(result.array,), workspace=scratch.array)
                for begin in (0, -4, 60, 2147483640):
                    first.array[...] = begin
                    scratch.array.fill(173)
                    call()
                    expected = graph.interpret(x=original.array, offset=first.array)[0]
                    np.testing.assert_array_equal(result.array, expected)
                    for guard in (original, first, result, scratch):
                        guard.check()

    def test_prepared_pointwise_updates_can_donate_after_reads(self):
        from aks.control_flow import loop_region
        from aks.indexed_reuse import merged_indexed_values
        from aks.loop_state import state_plan
        from aks.scatter_updates import inplace_states
        loop = fixture().outputs[0]
        region = loop_region(loop)
        leaders, moving = state_plan(region, loop.args[1:2])
        self.assertFalse(inplace_states(region, leaders, moving))
        self.assertEqual(inplace_states(region, leaders, moving,
            snapshots=merged_indexed_values(region.nodes, 16)), frozenset({0}))

    def test_flat_private_reads_and_static_uniqueness(self):
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True)
        for duplicate in (False, True):
            program = SVEReductionLowerer(fixture(duplicate), schedule, TARGET).lower()
            ops = list(walk(program.body))
            self.assertTrue(any(i.op == 'arm_gather' and
                                ('workspace' in i.attrs or i.attrs.get('dynamic_workspace')) for i in ops))
            self.assertEqual(any(i.op == 'arm_lane_before' for i in ops), duplicate)
            self.assertEqual(any(i.op == 'arm_gather' and i.attrs.get('unit_stride') for i in ops),
                             not duplicate)

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_native_bounds_masks_replays_and_duplicate_order(self):
        import numpy as np
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'indexed-loop-layout'
        compiler = Compiler(cache_dir=root / 'cache')
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True, state_rotation=True)
        for backend in ('c', 'llvm'):
            for dtype, storage in (('f32', 'f4'), ('i32', 'i4'), ('f16', 'f2'), ('bf16', bfloat16_dtype())):
                for duplicate in (False, True):
                    graph = fixture(duplicate, dtype)
                    executable = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
                    original = np.arange(64).reshape(4, 16).astype(storage)
                    x = guarded_copy(original)
                    offset = guarded_copy(np.array(0, 'i4'))
                    count = guarded_copy(np.array(3, 'i4'))
                    out = guarded_empty((4, 16), storage)
                    scratch = guarded_empty(executable.workspace_bytes, 'u1')
                    call = executable.prepare(x=x.array, offset=offset.array, count=count.array,
                                              outputs=(out.array,), workspace=scratch.array)
                    for first, trips in ((0, 0), (0, 1), (-3, 3), (48, 1), (49, 1),
                                         (55, 5), (-2147483648, 2), (2147483640, 2)):
                        offset.array[...] = first
                        count.array[...] = trips
                        scratch.array.fill(173)
                        call()
                        expected = graph.interpret(x=x.array, offset=offset.array, count=count.array)[0]
                        np.testing.assert_array_equal(out.array, expected)
                        np.testing.assert_array_equal(x.array, original)
                        for guard in (x, offset, count, out, scratch):
                            guard.check()


if __name__ == '__main__':
    unittest.main()
