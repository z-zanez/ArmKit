"""Adversarial assertion checks beyond the ordinary authoring workflow."""

import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import FrontendError, Kernel, KernelAssertionError, Schedule, input_tensor, jit, kernel
from aks.assertions import after, assertion, assertion_messages
from aks.ir import as_tensor, _rebuild
from aks.partition import partition
from test_auto_schedule import TARGET, offline_compiler


@kernel
def checked_condition(i, limit):
    assert i < 3, 'condition checked too often'
    return i < limit


@kernel
def condition_loop(x, limit):
    i = 0
    while checked_condition(i, limit):
        i += 1
    return x + i.cast('f32')


@kernel
def condition_break(x, limit):
    i = 0
    while checked_condition(i, limit):
        i += 1
        if i == 3:
            break
    return x + i.cast('f32')


@kernel
def checked_matrix(a, b, valid):
    assert valid, 'matrix rejected'
    return a @ b


@kernel
def global_check(x):
    assert x.sum() > 0, 'global sum must be positive'
    return x + 1


@kernel
def always_fails(x):
    assert False, 'static false remains checked'
    return x


@kernel
def invalid_predicate(x):
    assert x, 'not scalar bool'
    return x


@kernel
def invalid_message(x, valid):
    assert valid, x
    return x


class AssertionContractTests(unittest.TestCase):
    def test_condition_effect_runs_at_each_test_and_not_after_break(self):
        x = input_tensor('x', (7,))
        limit = input_tensor('limit', (), 'i32')
        for function in (condition_loop, condition_break):
            graph = function.trace(x, limit)
            for value in (graph, Kernel.from_json(graph.to_json())):
                for count in (0, 1, 2):
                    np.testing.assert_array_equal(value.interpret(x=np.zeros(7, 'f4'), limit=np.array(count, 'i4'))[0], count)
                if function is condition_loop:
                    with self.assertRaisesRegex(KernelAssertionError, 'too often'):
                        value.interpret(x=np.zeros(7, 'f4'), limit=np.array(4, 'i4'))
                else:
                    np.testing.assert_array_equal(value.interpret(x=np.zeros(7, 'f4'), limit=np.array(4, 'i4'))[0], 3)

    def test_global_predicate_not_partition_local(self):
        graph = global_check.trace(input_tensor('x', (8,)))
        plan = partition(graph, Schedule(threads=2, task_rows=4))
        x = np.array([-1]*4 + [2]*4, dtype='f4')
        for task in plan.tasks:
            actual = task.kernel.interpret(**task.bind(dict(x=x)))[0]
            np.testing.assert_array_equal(actual, x[task.start:task.stop]+1)

    def test_invalid_conditions_messages_and_effect_encoding(self):
        with self.assertRaises(FrontendError): invalid_predicate.trace(input_tensor('x', (3,)))
        with self.assertRaises(FrontendError):
            invalid_message.trace(input_tensor('x', (3,)), input_tensor('valid', (), 'bool'))
        token = as_tensor(0, 'i32')
        with self.assertRaises(TypeError): assertion(token, input_tensor('p', (2,), 'bool'), '', '')
        with self.assertRaises(TypeError): after(as_tensor(0., 'f32'), token)
        with self.assertRaises(ValueError): _rebuild('after', (token, token), {'ignore': True}, token.dtype)
        a, b = assertion(token, True, 'a', 'file:1'), assertion(token, True, 'b', 'file:2')
        with patch('aks.assertions.assertion_status', return_value=0x40000001):
            with self.assertRaisesRegex(ValueError, 'collision'): assertion_messages(Kernel('collision', (a, b)))

    def test_static_false_and_zero_volume(self):
        for size in (0, 3):
            graph = always_fails.trace(input_tensor('x', (size,)))
            with self.assertRaisesRegex(KernelAssertionError, 'static false'):
                graph.interpret(x=np.zeros(size, 'f4'))

    def test_matrix_and_predicate_codegen(self):
        from llvmlite import binding
        compiler = offline_compiler()
        matrix = checked_matrix.trace(input_tensor('a', (3, 5)), input_tensor('b', (5, 7)),
                                      input_tensor('valid', (), 'bool'))
        loops = [function.trace(input_tensor('x', (7,)), input_tensor('limit', (), 'i32'))
                 for function in (condition_loop, condition_break)]
        for graph in (matrix, *loops):
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                for backend in ('llvm', 'c'):
                    source, _, _ = compiler._source(graph, backend, schedule, TARGET)
                    if backend == 'llvm': binding.parse_assembly(source).verify()
        from aks.composition import plan_composition
        plan = plan_composition(matrix, compiler=compiler, target=TARGET)
        self.assertTrue(plan.dependencies)
        self.assertTrue(any(stage.schedule.matrix_engine == 'sme' for stage in plan.stages))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled native target required')
class NativeAssertionContractTests(unittest.TestCase):
    def test_direct_failure_has_source_and_preserves_abi_status(self):
        from aks.runtime import Compiler
        from test_assertion_language import checked
        graph = checked.trace(input_tensor('x', (7,)), input_tensor('limit', (), 'f32'))
        executable = Compiler().build(graph, schedule=Schedule(), backend='llvm')
        x, limit = np.zeros(7, 'f4'), np.array(-1, 'f4')
        call = executable.prepare(x=x, limit=limit)
        with self.assertRaisesRegex(KernelAssertionError, 'positive limit') as error:
            call()
        self.assertIn('test_assertion_language.py:', str(error.exception))
        self.assertIn(error.exception.status, assertion_messages(graph))
        limit[...] = 2
        np.testing.assert_array_equal(call()[0], x / 2)
        print('NATIVE_ASSERTION_DIAGNOSTICS_PASS', flush=True)

    def test_condition_matrix_and_full_input_checks(self):
        for backend in ('llvm', 'c'):
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                x, limit = np.zeros(7, 'f4'), np.array(4, 'i4')
                with jit(condition_break, backend=backend, schedule=schedule) as function:
                    np.testing.assert_array_equal(function(x, limit), 3)
                with jit(condition_loop, backend=backend, schedule=schedule) as function:
                    with self.assertRaisesRegex(RuntimeError, 'status'): function(x, limit)
                    limit[...] = 2
                    np.testing.assert_array_equal(function(x, limit), 2)
                a, b, valid = np.arange(15, dtype='f4').reshape(3, 5), np.ones((5, 7), 'f4'), np.array(True)
                with jit(checked_matrix, backend=backend, schedule=schedule) as function:
                    np.testing.assert_array_equal(function(a, b, valid), a @ b)
                    valid[...] = False
                    with self.assertRaisesRegex(RuntimeError, 'status'): function(a, b, valid)
                    valid[...] = True
                    np.testing.assert_array_equal(function(a, b, valid), a @ b)
                with jit(always_fails, backend=backend, schedule=schedule) as function:
                    with self.assertRaisesRegex(RuntimeError, 'status'): function(np.zeros(0, 'f4'))
            schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1), threads=2, task_rows=4)
            with jit(global_check, backend=backend, schedule=schedule) as function:
                x = np.array([-1]*4+[2]*4, dtype='f4')
                np.testing.assert_array_equal(function(x), x+1)
                x[...] = -1
                with self.assertRaisesRegex(RuntimeError, 'status'): function(x)
            print('NATIVE_ASSERTION_CONTRACT_PASS', backend, flush=True)


if __name__ == '__main__': unittest.main()
