"""Predicated expensive branches keep their scope inside structured regions."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, cond, for_loop, input_tensor, select, while_loop
from aks.select_math import register_region


def graph(kind, width=33):
    x = input_tensor('x', (width,))
    mask = input_tensor('mask', (width,))
    count = input_tensor('count', (), 'i32')

    def update(a, b, gate):
        shared = (a.cast('f64') * .125 + 2).cast('f32') ** 1.25
        condition = gate > 0
        return select(condition, shared + b * .125, a), select(condition, shared * .25, b)

    if kind == 'for':
        result = for_loop(count, (x, x * .5),
                          lambda i, a, b, gate: update(a, b, gate), captures=(mask,))
    elif kind == 'while':
        result = while_loop(lambda i, a, b, gate, end: i < end, (count * 0, x, x * .5),
            lambda i, a, b, gate, end: (i + 1, *update(a, b, gate)), captures=(mask, count))[1:]
    elif kind == 'nested':
        result = cond(count > 0,
            lambda a, gate, end: for_loop(end, (a, a * .5),
                lambda i, state, other, captured: update(state, other, captured), captures=(gate,)),
            lambda a, gate, end: (a, a * .5), captures=(x, mask, count))
    else:
        result = cond(count > 0, lambda a, gate: update(a, a * .5, gate),
                      lambda a, gate: (a, a * .5), captures=(x, mask))
    return Kernel('nested_select', result)


class RegionSelectTests(unittest.TestCase):
    def test_root_sources_are_unchanged(self):
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from test_loop_invariants import program_for
        a = input_tensor('a', (33,))
        gate = input_tensor('gate', (33,))
        value = (a + 2) ** 1.25
        condition = gate > 0
        kernel = Kernel('root', (select(condition, value + 1, a), select(condition, value * 2, a)))
        current = program_for(kernel, 'sve')
        with patch('aks.select_math.register_region', return_value=None):
            previous = program_for(kernel, 'sve')
        for emitter in (ArmCEmitter, ArmLLVMEmitter):
            self.assertEqual(emitter().emit(current), emitter().emit(previous))

    def test_actual_region_identity_and_external_observers(self):
        outer = Kernel('outer', input_tensor('outer', (33,)))
        driver = SimpleNamespace(kernel=outer)
        a = input_tensor('state_0', (33,))
        gate = input_tensor('capture_0', (33,))
        power = (a + 2) ** 1.25
        selected = select(gate > 0, power, a)
        observed = Kernel('observed', (selected, power))
        register_region(driver, observed.nodes, observed.outputs)
        self.assertNotIn(selected, driver._select_math_plans)
        private = Kernel('private', selected)
        register_region(driver, private.nodes, private.outputs)
        self.assertIn(selected, driver._select_math_plans)
        register_region(driver, observed.nodes, observed.outputs)
        self.assertNotIn(selected, driver._select_math_plans)
        other = input_tensor('state_0', (33,))
        self.assertNotIn(other, driver._select_math_plans)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeRegionSelectTests(unittest.TestCase):
    def test_loops_nested_control_masks_and_replay(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'region-select')
        for kind in ('for', 'while', 'nested', 'conditional'):
            kernel = graph(kind)
            for backend in ('c', 'llvm'):
                schedule = Schedule(**compiler.plan(kernel, backend=backend)['schedule'])
                self.assertEqual(schedule.matrix_engine, 'sve')
                candidate = compiler.build(kernel, backend=backend, schedule=schedule)
                with patch('aks.select_math.register_region', return_value=None):
                    previous = compiler.build(kernel, backend=backend, schedule=schedule)
                self.assertNotEqual(candidate.metadata['library_sha256'], previous.metadata['library_sha256'])
                values = guarded_copy(np.linspace(-1, 2, 33, dtype='f4'))
                gate = np.zeros(33, 'f4')
                arrays = dict(x=values.array[::-1], mask=gate, count=np.array(0, 'i4'))
                outputs = [guarded_empty((33,), 'f4') for _ in kernel.outputs]
                scratch = guarded_empty((candidate.workspace_bytes,), 'u1')
                call = candidate.prepare(**arrays, outputs=tuple(o.array for o in outputs), workspace=scratch.array)
                for count in (0, 1, 4, 0, 3):
                    arrays['count'][...] = count
                    for pattern in ('none', 'all', 'mixed'):
                        gate.fill(pattern != 'none')
                        if pattern == 'mixed': gate[::2] = 0
                        expected = previous(**arrays)
                        actual = call()
                        for a, b in zip(actual, expected):
                            np.testing.assert_array_equal(a.view('u4'), b.view('u4'))
                        for item in (*outputs, values, scratch): item.check()

    def test_external_power_observer_and_special_values(self):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'region-observer')
        x = input_tensor('x', (33,))
        gate = input_tensor('gate', (33,))
        count = input_tensor('count', (), 'i32')
        def body(i, a, observer, mask):
            power = a ** 1.25
            return select(mask > 0, power + 1, a), power
        kernel = Kernel('observed_power', for_loop(count, (x, x), body, captures=(gate,)))
        for backend in ('c', 'llvm'):
            schedule = Schedule(**compiler.plan(kernel, backend=backend)['schedule'])
            candidate = compiler.build(kernel, backend=backend, schedule=schedule)
            with patch('aks.select_math.register_region', return_value=None):
                previous = compiler.build(kernel, backend=backend, schedule=schedule)
            data = np.resize(np.array([0., -0., 1., -1., np.inf, -np.inf, np.nan], 'f4'), 33)
            for active in (0, 1):
                arguments = dict(x=data, gate=np.full(33, active, 'f4'), count=np.array(2, 'i4'))
                for a, b in zip(candidate(**arguments), previous(**arguments)):
                    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
                    finite = ~np.isnan(a)
                    np.testing.assert_array_equal(a[finite].view('u4'), b[finite].view('u4'))
