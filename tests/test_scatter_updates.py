"""Private indexed state updates preserve snapshots, masks and ordered writes."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, arange, constant_table, for_loop, gather, input_tensor, scatter
from aks.control_flow import loop_region
from aks.loop_state import state_plan
from aks import scatter_updates


def fixture(kind='matrix'):
    initial = input_tensor('x', (16,))
    weights = input_tensor('w', (4, 4))
    count = input_tensor('count', (), 'i32')

    def body(iteration, state, w):
        indices = arange(4) + (iteration % 4) * 4
        if kind == 'duplicate':
            indices = arange(4) % 2
        elif kind == 'masked':
            indices = constant_table((0, 3, 16, -1), dtype='i32')
        values = gather(state, indices)
        if kind != 'direct':
            values = (values.reshape(1, 4) @ w).reshape(4)
        return scatter(state, indices, values)

    result = for_loop(count, initial, body, captures=(weights,))
    return Kernel('indexed_state', result)


class ScatterUpdateTests(unittest.TestCase):
    def test_only_completed_old_reads_are_eligible(self):
        for kind, expected in (('matrix', True), ('duplicate', True), ('masked', True), ('direct', False)):
            graph = fixture(kind)
            loop = graph.outputs[0]
            region = loop_region(loop)
            leaders, moving = state_plan(region, loop.args[1:2])
            self.assertEqual(bool(scatter_updates.inplace_states(region, leaders, moving)), expected)

    def test_other_live_snapshot_blocks_donation(self):
        x = input_tensor('x', (16,))
        w = input_tensor('w', (4, 4))
        count = input_tensor('count', (), 'i32')

        def body(i, state, snapshot, weight):
            values = (state[:4].reshape(1, 4) @ weight).reshape(4)
            return scatter(state, arange(4), values), state

        result = for_loop(count, (x, x + 1), body, captures=(w,))
        region = loop_region(result[0])
        leaders, moving = state_plan(region, result[0].args[1:3])
        self.assertNotIn(0, scatter_updates.inplace_states(region, leaders, moving))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires allocated Arm worker')
    def test_native_integer_add_updates(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        x = input_tensor('x', (16,), 'i32')
        count = input_tensor('count', (), 'i32')

        def body(i, state):
            indices = arange(4) + (i % 4) * 4
            values = gather(state, indices).reshape(2, 2).sum(1)
            return scatter(state, indices[:2], values, reduction='add')

        graph = Kernel('integer_indexed_state', for_loop(count, x, body))
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'integer-scatter-updates'
        compiler = Compiler(cache_dir=root / 'cache')
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True, state_rotation=True)
        for backend in ('c', 'llvm'):
            executable = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
            original = guarded_copy(np.arange(16, dtype='i4') - 8)
            steps = guarded_copy(np.array(0, 'i4'))
            output = guarded_empty((16,), 'i4')
            scratch = guarded_empty(executable.workspace_bytes, 'u1')
            call = executable.prepare(x=original.array, count=steps.array,
                outputs=(output.array,), workspace=scratch.array)
            for n in (0, 1, 3, 9):
                steps.array[...] = n
                scratch.array.fill(0xa5)
                call()
                expected = graph.interpret(x=original.array, count=steps.array)[0]
                np.testing.assert_array_equal(output.array, expected)
                np.testing.assert_array_equal(original.array, np.arange(16, dtype='i4') - 8)
                for value in (original, steps, output, scratch):
                    value.check()

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires allocated Arm worker')
    def test_native_backends_and_replays(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'scatter-updates'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(31103199)
        original = scatter_updates.donate
        selected = []

        def record(driver, node):
            result = original(driver, node)
            if result is not None:
                selected.append(result)
            return result

        for backend in ('llvm', 'c'):
            for kind in ('matrix', 'duplicate', 'masked', 'direct'):
                schedule = Schedule(matrix_engine='sve' if kind == 'direct' else 'sme',
                    tile=(1, 16, 1) if kind == 'direct' else (16, 32, 32),
                    workspace_reuse=True, state_rotation=True)
                graph = fixture(kind)
                executables = []
                before = len(selected)
                for enabled in (False, True):
                    with (patch.object(scatter_updates, 'donate', record) if enabled else
                          patch.object(scatter_updates, 'inplace_states', return_value=frozenset())):
                        executables.append(compiler.build(graph, backend=backend, schedule=schedule).native(compiler))
                self.assertEqual(len(selected) > before, kind != 'direct')
                if kind != 'direct':
                    self.assertLess(executables[1].workspace_bytes, executables[0].workspace_bytes)
                x = guarded_copy(rng.normal(0, .1, (16,)).astype('f4'))
                w = guarded_copy(rng.normal(0, .1, (4, 4)).astype('f4'))
                count = guarded_copy(np.array(0, 'i4'))
                for steps in (0, 1, 3, 7):
                    count.array[...] = steps
                    for replay in range(2):
                        initial = x.array.copy()
                        results = []
                        for exe in executables:
                            output = guarded_empty((16,), 'f4')
                            scratch = guarded_empty(exe.workspace_bytes, 'u1')
                            scratch.array.fill(0xa5)
                            output.array.fill(np.nan)
                            call = exe.prepare(x=x.array, w=w.array, count=count.array,
                                outputs=(output.array,), workspace=scratch.array)
                            call()
                            output.check(); scratch.check()
                            results.append(output.array.copy())
                        np.testing.assert_array_equal(results[0].view('u4'), results[1].view('u4'))
                        expected = graph.interpret(x=x.array, w=w.array, count=count.array)[0]
                        np.testing.assert_allclose(results[1], expected, rtol=2e-5, atol=1e-7)
                        np.testing.assert_array_equal(x.array.view('u4'), initial.view('u4'))
                        for item in (x, w, count):
                            item.check()
                        x.array[...] = rng.normal(0, .1, (16,))


if __name__ == '__main__':
    unittest.main()
