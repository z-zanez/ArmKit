"""General power reuse inside iterative kernels, including sedimentation factors."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, for_loop, input_tensor, while_loop, select
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.loop_invariants import pointwise_candidates, invariant_values
from test_loop_invariants import program_for
from test_control_flow import walk
from test_workspace_reuse import check_plan


def power_graph(width=33, *, dtype='f32', counted=False, exponent=.4,
                varying=False, masked=False, trips=None):
    x = input_tensor('x', (width,), dtype)
    pressure = input_tensor('pressure', (width,), dtype)
    steps = input_tensor('steps', (), 'i32')
    def update(state, values):
        source = state if varying else values
        factor = (100000 / source) ** exponent
        term = select(state > .25, factor, state) if masked else factor
        return state * .5 + term * .125
    if counted:
        result = for_loop(steps if trips is None else trips, x,
                          lambda i, state, values: update(state, values), captures=(pressure,))
    else:
        result = while_loop(lambda i, state, values, end: i < end, (steps * 0, x),
            lambda i, state, values, end: (i + 1, update(state, values)), captures=(pressure, steps))[1]
    return Kernel('power_invariant', result)


class PowerInvariantTests(unittest.TestCase):
    def test_selection_both_operands_budget_and_partial_demand(self):
        pressure = input_tensor('capture_0', (33,))
        exponent = input_tensor('capture_1', (33,))
        moving = input_tensor('state_0', (33,))
        for base, power, expected in ((pressure, exponent, True), (moving, exponent, False),
                                      (pressure, moving, False), (pressure, .4, True),
                                      (pressure, 0, False), (pressure, 1, False), (pressure, 2, False)):
            graph = Kernel('selection', base ** power)
            selected = pointwise_candidates(graph.nodes, (0,), {0},
                {pressure: (0, 'f32'), exponent: (192, 'f32')})
            self.assertEqual(bool(selected), expected)
        graph = Kernel('partial', (pressure ** .4)[::2])
        self.assertFalse(pointwise_candidates(graph.nodes, (), (), {pressure: (0, 'f32')}))
        graph = Kernel('masked', select(moving > 0, (pressure ** .4) * 2, moving))
        self.assertFalse(pointwise_candidates(graph.nodes, (0,), {0}, {pressure: (0, 'f32')}))
        graph = Kernel('budget', pressure ** .4)
        self.assertFalse(pointwise_candidates(graph.nodes, (), (), {}))
        self.assertIn(graph.outputs[0], invariant_values(graph.nodes, (), ()))

    def test_codegen_short_loops_moving_state_and_workspace(self):
        for engine in ('scalar', 'sve'):
            emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
            for trips, varying, exponent, changed in ((0, False, .4, False), (1, False, .4, False),
                    (4, False, .4, True), (4, True, .4, False), (4, False, 2, False)):
                graph = power_graph(counted=True, trips=trips, varying=varying, exponent=exponent)
                current = program_for(graph, engine)
                with patch('aks.loop_invariants.pointwise_candidates', return_value=frozenset()):
                    previous = program_for(graph, engine)
                check_plan(self, current.workspace_plan)
                if changed:
                    self.assertTrue(any(i.op == 'if' and any(v.op in {'pow', 'arm_pow'}
                        for v in walk(i.body)) for i in walk(current.body)))
                for emitter in emitters:
                    self.assertEqual(emitter().emit(current) != emitter().emit(previous), changed)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativePowerInvariantTests(unittest.TestCase):
    def test_automatic_backends_types_loops_masks_replay_and_guards(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=Path(temporary) / 'cache')
            for backend in ('c', 'llvm'):
                for dtype in ('f32', 'f64'):
                    for counted in (False, True):
                        for masked in (False, True):
                            graph = power_graph(dtype=dtype, counted=counted, masked=masked)
                            schedule = Schedule(**compiler.plan(graph, backend=backend)['schedule'])
                            if dtype == 'f32':
                                self.assertEqual(schedule.matrix_engine, 'sve')
                            with patch('aks.loop_invariants.pointwise_candidates', return_value=frozenset()):
                                before = compiler.build(graph, backend=backend, schedule=schedule)
                            after = compiler.build(graph, backend=backend, schedule=schedule)
                            if masked:
                                self.assertEqual(after.metadata['library_sha256'], before.metadata['library_sha256'])
                            storage = 'f4' if dtype == 'f32' else 'f8'
                            inputs = dict(x=guarded_copy(np.linspace(-.5, 1, 33, dtype=storage)),
                                pressure=guarded_copy(np.linspace(20000, 100000, 33, dtype=storage)),
                                steps=guarded_copy(np.array(0, 'i4')))
                            arrays = {name: value.array for name, value in inputs.items()}
                            if counted:
                                arrays['pressure'] = arrays['pressure'][::-1]
                            outputs = [guarded_empty((33,), storage) for _ in range(2)]
                            work = [guarded_empty((exe.workspace_bytes,), 'u1') for exe in (before, after)]
                            calls = [exe.prepare(**arrays, outputs=(out.array,), workspace=scratch.array)
                                for exe, out, scratch in zip((before, after), outputs, work)]
                            for count in (-1, 0, 1, 7, 3, 0):
                                arrays['steps'][...] = count
                                arrays['pressure'][:] = np.linspace(20000 + count * 10, 100000, 33, dtype=storage)
                                a, b = (call()[0] for call in calls)
                                np.testing.assert_array_equal(a.view('u4' if dtype == 'f32' else 'u8'), b.view('u4' if dtype == 'f32' else 'u8'))
                                for guard in (*inputs.values(), *outputs, *work): guard.check()
                            arrays['pressure'][:8] = [0., -0., -1., np.inf, -np.inf, np.nan, 1., 2.]
                            arrays['steps'][...] = 2
                            a, b = (call()[0] for call in calls)
                            np.testing.assert_array_equal(a, b)
                            valid = ~np.isnan(a)
                            np.testing.assert_array_equal(a[valid].view('u4' if dtype == 'f32' else 'u8'), b[valid].view('u4' if dtype == 'f32' else 'u8'))
                            if masked:
                                arrays['pressure'].fill(50000)
                                for initial in (0., 1.):
                                    arrays['x'].fill(initial)
                                    a, b = (call()[0] for call in calls)
                                    np.testing.assert_array_equal(a, b)

    def test_nested_entry_reset_and_exported_execution(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compiler = Compiler(cache_dir=root / 'cache')
            x = input_tensor('x', (19,))
            graph = Kernel('nested_power_entries', for_loop(3, x,
                lambda i, state: for_loop(2, state,
                    lambda j, inner, values: inner * .5 + values ** .4, captures=(state,))))
            for backend in ('c', 'llvm'):
                schedule = Schedule(**compiler.plan(graph, backend=backend)['schedule'])
                self.assertEqual(schedule.matrix_engine, 'sve')
                with patch('aks.loop_invariants.pointwise_candidates', return_value=frozenset()):
                    before = compiler.build(graph, backend=backend, schedule=schedule)
                after = compiler.build(graph, backend=backend, schedule=schedule)
                path = root / backend
                export_bundle(after, path)
                with patch('subprocess.run', side_effect=AssertionError('exported kernel recompiled')):
                    loaded = OperatorBundle(path).load()
                for offset in (0., 1., .5):
                    values = np.linspace(.125 + offset, 2., 19, dtype='f4')[::-1]
                    np.testing.assert_array_equal(loaded(x=values)[0].view('u4'), before(x=values)[0].view('u4'))


if __name__ == '__main__':
    unittest.main()
