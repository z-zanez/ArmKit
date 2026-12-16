"""Automatic mixed-engine JIT retains reference effects and source contracts."""

from contextlib import ExitStack
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from _test_compat import enter_context
from unittest.mock import patch

import numpy as np

from aks import Buffer, Schedule, atomic_add, atomic_load, jit, load, store
from aks.lowering import lower
from aks.runtime import Executable
from test_atomic_memory import CC, FUNCTION, HAVE_LLVM, host_function
from test_auto_schedule import TARGET
import test_group


def update_product(a, b, state: Buffer, count):
    view = state[:, ::-1].T
    first = load(view, 0)
    for i in range(count):
        store(view, 0, load(view, 0) + 1)
    product = (a * load(view, 0)) @ b
    store(view, 1, product.sum(1).sum(0))
    return product, [first, load(view, 0), load(view, 1)]


def atomic_product(a, b, state: Buffer, enabled):
    first = 0.0
    if enabled:
        first = atomic_add(state[:, ::-1].T, 0, 1.0)
    product = (a * first) @ b
    atomic_add(state, 0, product.sum(1).sum(0))
    return product, first, atomic_load(state, 0)


def checked_product(a, b, state: Buffer, accepted):
    store(state, 0, load(state, 0) + 1)
    assert accepted, 'composition rejected'
    product = a @ b
    store(state, 1, product.sum(1).sum(0))
    return product


def samples():
    return (np.arange(6, dtype='f4').reshape(2, 3), np.ones((3, 2), 'f4'),
            np.array([[2, 3], [5, 7]], 'f4'), np.array(2, 'i4'))


def expected_update(a, b, state, count):
    first = state[0, 1].copy()
    state[0, 1] += int(count)
    product = (a * state[0, 1]) @ b
    state[1, 1] = product.sum()
    return product, [first, state[0, 1].copy(), state[1, 1].copy()]


def check_update(actual, expected):
    np.testing.assert_array_equal(actual[0], expected[0])
    for value, reference in zip(actual[1], expected[1]):
        np.testing.assert_array_equal(value, reference)


class MutableJITCompositionTests(unittest.TestCase):
    force_composition = True

    def setUp(self):
        fixture = test_group.GroupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        if self.force_composition:
            # Isolate composition contracts now that whole-region SME is legal.
            enter_context(self, patch('aks.auto_schedule._default_schedule',
                return_value=Schedule(matrix_engine='sve', tile=(1, 16, 1))))

    def wrap(self, source=update_product, **options):
        return jit(source, compiler=self.fixture.compiler, target=TARGET,
                   pool=self.fixture.pool, **options)

    def test_default_selects_mixed_stages_cache_and_replay(self):
        for backend in ('c', 'llvm'):
            arrays = samples()
            reference = tuple(x.copy() for x in arrays)
            function = self.wrap(backend=backend)
            compiled = function.compile(*arrays)
            self.assertIsNone(compiled.schedule)
            self.assertIn('sme', [s.matrix_engine for s in compiled.stage_schedules])
            self.assertIn('sve', [s.matrix_engine for s in compiled.stage_schedules])
            self.assertIs(function.compile(*arrays), compiled)
            np.testing.assert_array_equal(arrays[2], reference[2])
            call = compiled.prepare(*arrays)
            with patch.object(self.fixture.compiler, 'build', side_effect=AssertionError('recompiled')):
                for count in (2, 0, 3):
                    arrays[3][...] = reference[3][...] = count
                    check_update(call(), expected_update(*reference))
                    np.testing.assert_array_equal(arrays[2], reference[2])
            with patch('aks.function_bundle.export_function', return_value='bundle') as export:
                self.assertEqual(call.export('not-created'), 'bundle')
                export.assert_called_once_with(compiled, 'not-created', prepared=call)
            call.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'): call()
        self.assertFalse(self.fixture.errors)

    def test_conditional_atomics_are_not_repeated(self):
        for backend in ('c', 'llvm'):
            a, b, state, _ = samples()
            enabled = np.array(True)
            compiled = self.wrap(atomic_product, backend=backend).compile(a, b, state, enabled)
            self.assertIsNone(compiled.schedule)
            call = compiled.prepare(a, b, state, enabled)
            for active in (True, False, True):
                enabled[...] = active
                before = state.copy()
                first = before[0, 1] if active else 0.
                product = (a * first) @ b
                expected_state = before.copy()
                expected_state[0, 1] += int(active)
                expected_state[0, 0] += product.sum()
                actual = call()
                np.testing.assert_array_equal(actual[0], product)
                self.assertEqual(actual[1], first)
                self.assertEqual(actual[2], expected_state[0, 0])
                np.testing.assert_array_equal(state, expected_state)

    def test_strided_results_do_not_change_contiguous_reference_contract(self):
        for backend in ('c', 'llvm'):
            arrays = samples()
            reference = tuple(x.copy() for x in arrays)
            compiled = self.wrap(backend=backend).compile(*arrays)
            backing = np.full((2, 4), -57, 'f4')
            output = (backing[:, ::-2], [np.empty((), 'f4') for _ in range(3)])
            actual = compiled.prepare(*arrays, outputs=output)()
            self.assertIs(actual[0], output[0])
            check_update(actual, expected_update(*reference))
            np.testing.assert_array_equal(backing[:, ::2], -57)
            np.testing.assert_array_equal(arrays[2], reference[2])

    def test_arm_stages_verify_with_strided_results(self):
        if not HAVE_LLVM: self.skipTest('llvmlite required')
        from llvmlite import binding
        compiled = self.wrap().compile(*samples())
        for stage in compiled.executable.plan.stages:
            source, _, _ = self.fixture.compiler._source(stage.kernel, 'llvm', stage.schedule, TARGET)
            binding.parse_assembly(source).verify()

    def test_tutorial_uses_normal_jit(self):
        from examples.source_mutable_composition import projection, exercise
        exercise(self.wrap(projection))

    def test_explicit_schedule_and_planner_failure_keep_direct_path(self):
        for explicit in (True, False):
            arrays = samples()
            expected = expected_update(*(x.copy() for x in arrays))
            function = self.wrap(**({'schedule': Schedule()} if explicit else {}))
            with patch('aks.composition.plan_composition', side_effect=NotImplementedError('unsupported')):
                compiled = function.compile(*arrays)
            self.assertIsNotNone(compiled.schedule)
            check_update(compiled(*arrays), expected)

    def test_build_failure_does_not_silently_execute_or_cache(self):
        arrays = samples()
        state = arrays[2].copy()
        function = self.wrap()
        with patch('aks.composition.CompositionPlan.build', side_effect=RuntimeError('build failed')):
            with self.assertRaisesRegex(RuntimeError, 'build failed'): function.compile(*arrays)
        self.assertFalse(function._compiled)
        np.testing.assert_array_equal(arrays[2], state)

    def test_root_alias_readonly_and_metadata_guards(self):
        a, b, state, count = samples()
        function = self.wrap()
        call = function.prepare(a, b, state, count)
        state.flags.writeable = False
        with self.assertRaisesRegex(ValueError, 'metadata|writable'): call()
        with self.assertRaisesRegex(ValueError, 'writable'): function.prepare(a, b, state, count)
        state.flags.writeable = True
        state.shape = (4,)
        with self.assertRaisesRegex(ValueError, 'metadata'): call()
        state.shape = (2, 2)
        with self.assertRaisesRegex(ValueError, 'alias'):
            function.prepare(a[:, :2], state, state, count)
        reference = tuple(x.copy() for x in (a, b, state, count))
        check_update(call(), expected_update(*reference))


@unittest.skipUnless(CC and HAVE_LLVM, 'host C compiler and llvmlite required')
class HostGeneratedMutableCompositionTests(MutableJITCompositionTests):
    """Actual generated stage execution, using a portable graph-dispatch fixture.

    Stage schedules are lowered to scalar host code with private host scratch,
    independently of the inspected SME/SVE sources. This does not validate Arm
    execution, native pools or the Arm stage workspace size.
    """

    def setUp(self):
        super().setUp()
        self.stack = enter_context(self, ExitStack())
        compiler = self.fixture.compiler

        def build(kernel, *, schedule, backend, target, pool=None):
            self.assertEqual(schedule.threads, 1)
            executable = Executable.__new__(Executable)
            executable._resolver = None
            executable.kernel = kernel
            executable.library = Path('host-generated-stage')
            program = lower(kernel, Schedule(output_layout=schedule.output_layout))
            executable.workspace_bytes = compiler.inspect(kernel, schedule=schedule,
                backend=backend, target=target).workspace_bytes
            executable.metadata = {'metadata': {'abi': 3 if schedule.output_layout == 'strided' else 2,
                                                'schedule': program.schedule.to_dict()}}
            executable._check_target = lambda current=None: None
            native = self.stack.enter_context(host_function(program, backend))
            scratch = np.empty((program.workspace_bytes + 7) // 8, 'u8')
            executable._call = FUNCTION(lambda inputs, outputs, strides, workspace:
                native(inputs, outputs, strides, scratch.ctypes.data))
            return executable

        compiler.build = build

    def test_partial_failure_retains_prior_write_and_recovers(self):
        for backend in ('c', 'llvm'):
            a, b, state, _ = samples()
            accepted = np.array(False)
            function = self.wrap(checked_product, backend=backend)
            call = function.prepare(a, b, state, accepted)
            with self.assertRaises(RuntimeError): call()
            np.testing.assert_array_equal(state, [[3, 3], [5, 7]])
            accepted[...] = True
            np.testing.assert_array_equal(call(), a @ b)
            np.testing.assert_array_equal(state, [[4, (a @ b).sum()], [5, 7]])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch required')
    def test_pytorch_prepared_call_tracks_updates_and_failed_writes(self):
        import torch
        for backend in ('c', 'llvm'):
            arrays = samples()
            reference = tuple(x.copy() for x in arrays)
            tensors = tuple(torch.from_numpy(x) for x in arrays)
            function = self.wrap(backend=backend)
            compiled = function.compile(*tensors)
            self.assertIsNone(compiled.schedule)
            call = compiled.prepare(*tensors)
            for _ in range(2):
                version = tensors[2]._version
                actual = call()
                check_update((actual[0].numpy(), [x.numpy() for x in actual[1]]), expected_update(*reference))
                self.assertGreater(tensors[2]._version, version)
                np.testing.assert_array_equal(arrays[2], reference[2])
            accepted = torch.tensor(False)
            checked = self.wrap(checked_product, backend=backend).prepare(*tensors[:3], accepted)
            version = tensors[2]._version
            state = arrays[2].copy()
            with self.assertRaises(RuntimeError): checked()
            state[0, 0] += 1
            np.testing.assert_array_equal(arrays[2], state)
            self.assertGreater(tensors[2]._version, version)


class ReferenceOutputContracts(unittest.TestCase):
    def test_low_level_output_backed_access_still_rejects_strided_layout(self):
        from aks.atomic_memory import validate_program as validate_atomics
        from aks.reference_memory import validate_program as validate_references, reference_instruction
        from test_atomic_memory import make_program
        atomic = make_program()
        with self.assertRaisesRegex(ValueError, 'output-backed.*contiguous'):
            validate_atomics(replace(atomic, schedule=Schedule(output_layout='strided')))
        read = reference_instruction('read', atomic.body[0].result, result=atomic.body[3].result)
        ordinary = replace(atomic, body=[read], schedule=Schedule(output_layout='strided'))
        with self.assertRaisesRegex(ValueError, 'output-backed.*contiguous'):
            validate_references(ordinary)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled SME/SVE execution required')
class NativeMutableJITCompositionTests(unittest.TestCase):
    def test_default_jit_replay_and_compiler_free_export(self):
        from aks import ProgramBundle, Target
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        with NativePool(2, compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                arrays = samples()
                reference = tuple(x.copy() for x in arrays)
                function = jit(update_product, compiler=compiler, target=Target.host(),
                               backend=backend, pool=pool)
                with patch('aks.auto_schedule._default_schedule',
                           return_value=Schedule(matrix_engine='sve', tile=(1, 16, 1))):
                    compiled = function.compile(*arrays)
                self.assertIsNone(compiled.schedule)
                call = compiled.prepare(*arrays)
                for _ in range(3):
                    check_update(call(), expected_update(*reference))
                    np.testing.assert_array_equal(arrays[2], reference[2])
                with tempfile.TemporaryDirectory() as directory:
                    destination = Path(directory) / 'bundle'
                    call.export(destination)
                    bindings = dict(call.program_bindings)
                    with patch.object(Compiler, '__init__', side_effect=AssertionError('compiler created')):
                        with ProgramBundle(destination).prepare(bindings, pool=pool) as deployed:
                            deployed()
                    expected = expected_update(*reference)
                    check_update((bindings['_aks_output_0'], [bindings['_aks_output_'+str(i)]
                                 for i in range(1, 4)]), expected)
                    np.testing.assert_array_equal(arrays[2], reference[2])


if __name__ == '__main__': unittest.main()
