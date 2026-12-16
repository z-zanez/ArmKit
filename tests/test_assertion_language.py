"""Source assertions retain ordered, lazy dependencies through structured IR."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, jit, kernel, load_function
from aks.assertions import KernelAssertionError, assertion_messages
from aks.transforms import common_subexpressions
from test_auto_schedule import TARGET, offline_compiler


@kernel
def checked(x, limit):
    assert limit > 0, 'positive limit required'
    return x / limit


@kernel
def helper(x):
    assert x > 0, 'helper requires positive value'
    return x + 1


@kernel
def unused_helper(x, limit):
    unused = helper(limit)
    return x


@kernel
def ignored_helper(x, limit):
    helper(limit)
    return x


@kernel
def branching(x, limit):
    if limit > 0:
        assert limit < 3, 'small positive limit required'
    return x + 1


@kernel
def early_return(x, limit):
    if limit < 0:
        assert limit > -3, 'negative limit too small'
        return x - 1
    assert limit > 0, 'zero limit'
    return x + 1


@kernel
def assertion_loop(x, count):
    for i in range(count):
        if i == 1:
            continue
        assert i < 3, 'loop limit'
        if i == 2:
            break
    return x


@kernel
def failing_loop(x, count):
    for i in range(count):
        assert i < 2, 'iteration too large'
    return x


@kernel
def while_checks(x, count):
    i = 0
    while i < count:
        assert i < 2, 'while iteration too large'
        i += 1
    return x


@kernel
def short_circuit(x, limit):
    if limit > 0 and helper(limit) > 2:
        return x + 1
    return x


@kernel
def ordered(x, limit):
    assert limit > 0, 'first failure'
    assert limit > 1, 'second failure'
    return x


def graph(function, length=7, integer=False):
    return function.trace(input_tensor('x', (length,)),
                          input_tensor('limit' if not integer else 'count', (), 'i32' if integer else 'f32'))


class AssertionLanguageTests(unittest.TestCase):
    def variants(self, value):
        return value, common_subexpressions(value), Kernel.from_json(value.to_json())

    def test_unused_results_and_empty_outputs(self):
        for function in (checked, unused_helper, ignored_helper):
            for length in (0, 7):
                for value in self.variants(graph(function, length)):
                    x = np.arange(length, dtype='f4')
                    self.assertEqual(len(value.interpret(x=x, limit=np.array(2, 'f4'))), 1)
                    with self.assertRaises(KernelAssertionError):
                        value.interpret(x=x, limit=np.array(-1, 'f4'))

    def test_branch_and_return_laziness(self):
        x = np.arange(7, dtype='f4')
        for function in (branching, early_return, short_circuit):
            for value in self.variants(graph(function)):
                for limit in (-1, 1, 2):
                    value.interpret(x=x, limit=np.array(limit, 'f4'))
        with self.assertRaisesRegex(KernelAssertionError, 'small positive'):
            graph(branching).interpret(x=x, limit=np.array(3, 'f4'))
        with self.assertRaisesRegex(KernelAssertionError, 'zero limit'):
            graph(early_return).interpret(x=x, limit=np.array(0, 'f4'))

    def test_loops_and_exits(self):
        x = np.arange(7, dtype='f4')
        for function in (assertion_loop, failing_loop, while_checks):
            for value in self.variants(graph(function, integer=True)):
                for count in (-1, 0, 1, 2):
                    np.testing.assert_array_equal(value.interpret(x=x, count=np.array(count, 'i4'))[0], x)
                if function is assertion_loop:
                    value.interpret(x=x, count=np.array(6, 'i4'))
                else:
                    with self.assertRaisesRegex(KernelAssertionError, 'iteration too large'):
                        value.interpret(x=x, count=np.array(3, 'i4'))

    def test_first_failure_and_source(self):
        value = graph(ordered)
        for limit, message in ((0, 'first failure'), (1, 'second failure')):
            with self.assertRaisesRegex(KernelAssertionError, message) as caught:
                value.interpret(x=np.arange(7, dtype='f4'), limit=np.array(limit, 'f4'))
            self.assertIn('test_assertion_language.py:', str(caught.exception))
            self.assertIn(caught.exception.status, assertion_messages(value))

    def test_partition_keeps_full_predicate(self):
        from aks.partition import partition
        for length in (0, 131):
            value = graph(checked, length)
            plan = partition(value, Schedule(threads=2, task_rows=32))
            bindings = dict(x=np.arange(length, dtype='f4'), limit=np.array(2, 'f4'))
            for task in plan.tasks:
                task.kernel.interpret(**task.bind(bindings))
                bindings['limit'][...] = 0
                with self.assertRaisesRegex(KernelAssertionError, 'positive limit'):
                    task.kernel.interpret(**task.bind(bindings))
                bindings['limit'][...] = 2

    def test_both_emitters_and_empty_effects(self):
        from llvmlite import binding
        compiler = offline_compiler()
        for function, integer in ((checked, False), (early_return, False), (failing_loop, True),
                                  (while_checks, True), (short_circuit, False), (assertion_loop, True)):
            for length in (0, 7):
                value = graph(function, length, integer)
                for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                    for backend in ('llvm', 'c'):
                        source, _, _ = compiler._source(value, backend, schedule, TARGET)
                        import re
                        from aks.assertions import assertion_messages
                        pattern = r'\bret i32 (\d+)\b' if backend == 'llvm' else r'\breturn (\d+)\b'
                        emitted = {int(code) for code in re.findall(pattern, source) if int(code) >= 0x40000000}
                        self.assertTrue(emitted, 'runtime assertions disappeared from generated code')
                        self.assertLessEqual(emitted, assertion_messages(value).keys())
                        if backend == 'llvm': binding.parse_assembly(source).verify()


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'native target required')
class NativeAssertionLanguageTests(unittest.TestCase):
    def test_parallel_failure_and_recovery(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        for backend in ('llvm', 'c'):
            for length in (0, 131):
                x, limit = np.arange(length, dtype='f4'), np.array(2, 'f4')
                with jit(checked, compiler=compiler, backend=backend,
                         schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), threads=2, task_rows=32)) as program:
                    np.testing.assert_array_equal(program(x, limit), x / 2)
                    limit[...] = 0
                    with self.assertRaisesRegex(RuntimeError, 'status'):
                        program(x, limit)
                    limit[...] = 2
                    np.testing.assert_array_equal(program(x, limit), x / 2)
            print('NATIVE_ASSERTION_PARALLEL_PASS', backend, flush=True)

    def test_failure_recovery_and_export(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        for backend in ('llvm', 'c'):
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                for length in (0, 7):
                    x, limit = np.arange(length, dtype='f4'), np.array(2, 'f4')
                    with jit(checked, compiler=compiler, backend=backend, schedule=schedule) as program:
                        with program.prepare(x, limit) as call:
                            np.testing.assert_array_equal(call(), x / 2)
                            limit[...] = -1
                            with self.assertRaisesRegex(RuntimeError, 'status'):
                                call()
                            limit[...] = 2
                            np.testing.assert_array_equal(call(), x / 2)
                            with tempfile.TemporaryDirectory() as directory:
                                destination = Path(directory) / 'checked'
                                call.export(destination)
                                with patch.object(Compiler, '__init__', side_effect=AssertionError('compiler on load')):
                                    with load_function(destination) as loaded:
                                        np.testing.assert_array_equal(loaded(x, limit), x / 2)
                                        limit[...] = -1
                                        with self.assertRaisesRegex(RuntimeError, 'status'):
                                            loaded(x, limit)
                    print('NATIVE_ASSERTION_REPLAY_PASS', backend, schedule.matrix_engine, length, flush=True)

    def test_branches_loops_and_unused_helpers(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        for backend in ('llvm', 'c'):
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                for function, integer, good, bad in ((early_return, False, -1, 0),
                        (failing_loop, True, 0, 3), (while_checks, True, 2, 3),
                        (ignored_helper, False, 2, -1), (unused_helper, False, 2, -1)):
                    x, limit = np.arange(7, dtype='f4'), np.array(good, 'i4' if integer else 'f4')
                    with jit(function, compiler=compiler, backend=backend, schedule=schedule) as program:
                        program(x, limit)
                        limit[...] = bad
                        with self.assertRaisesRegex(RuntimeError, 'status'):
                            program(x, limit)
                        limit[...] = good
                        program(x, limit)
                print('NATIVE_ASSERTION_CONTROL_PASS', backend, schedule.matrix_engine, flush=True)


if __name__ == '__main__': unittest.main()
