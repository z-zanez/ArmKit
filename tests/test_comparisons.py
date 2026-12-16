"""Comparison semantics independently checked against NumPy and native backends."""

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import FrontendError, Kernel, Schedule, Target, bfloat16_dtype, input_tensor, kernel, select
from aks.partition import partition
from aks.transforms import common_subexpressions
from test_auto_schedule import TARGET, offline_compiler


@kernel
def compare(x, y):
    return x < y, x <= y, x == y, x != y, x >= y, x > y


@kernel
def reflected(x):
    return 0 <= x, 0 >= x, 0 == x, 0 != x, x.eq(0), x.ne(0)


@kernel
def boolean_equal(x, y):
    return x == y, x != y, True == x, False != x


@kernel
def compare_control(x, count):
    value = x
    i = 0
    while i <= count:
        if i != 1:
            value = value * .5
        i = i + 1
    if count == 0:
        value = value + 1
    return value


def comparison_inputs(dtype):
    numpy_type = bfloat16_dtype() if dtype == 'bf16' else {
        'f16': 'f2', 'f32': 'f4', 'f64': 'f8', 'i8': 'i1', 'u8': 'u1', 'i32': 'i4'}[dtype]
    if dtype in ('i8', 'u8', 'i32'):
        info = np.iinfo(numpy_type)
        values = [info.min, info.min+1, 0, 1, info.max-1, info.max]
        if dtype == 'i32': values += [16777216, 16777217, -16777216, -16777217]
    else:
        values = [-np.inf, -1, -0., 0., 1, np.inf, np.nan, np.nan, 1.5]
    x = np.resize(np.array(values, dtype=numpy_type), (3, 35))[:, ::-1]
    y = np.resize(np.array(values, dtype=numpy_type), (1, 35))[:, ::-1]
    return x, y


def expected_comparisons(x, y):
    return tuple(op(x, y) for op in (np.less, np.less_equal, np.equal, np.not_equal,
                                    np.greater_equal, np.greater))


def matrix_comparison_cases():
    a = np.arange(85, dtype='f4').reshape(17, 5)/32
    b = np.arange(45, dtype='f4').reshape(5, 9)/32
    limits = (a @ b).copy()
    limits[:, ::3] = np.nan
    limits[:, 1::3] = np.inf
    ta, tb, limit = input_tensor('a', a.shape), input_tensor('b', b.shape), input_tensor('limit', limits.shape)
    product = ta @ tb
    masks = (product <= limit, product >= limit, product.eq(limit), product.ne(limit))
    reference = (a@b <= limits, a@b >= limits, a@b == limits, a@b != limits)
    return tuple((Kernel('matrix_compare', select(mask, product, -5.)),
                  {'a': a, 'b': b, 'limit': limits}, np.where(expected, a@b, -5.))
                 for mask, expected in zip(masks, reference))


class ComparisonTests(unittest.TestCase):
    def test_reference_roundtrip_all_numeric_types(self):
        for dtype in ('i8', 'u8', 'i32', 'f16', 'bf16', 'f32', 'f64'):
            x, y = comparison_inputs(dtype)
            graph = compare.trace(input_tensor('x', ('M', 35), dtype), input_tensor('y', (1, 35), dtype))
            graph = Kernel.from_json(graph.to_json()).specialize({'M': 3})
            for candidate in (graph, common_subexpressions(graph)):
                actual = candidate.interpret(x=x, y=y)
                for result, expected in zip(actual, expected_comparisons(x, y)):
                    np.testing.assert_array_equal(result, expected)
                    self.assertEqual(result.dtype, np.dtype('bool'))

    def test_reflection_empty_scalar_and_boolean(self):
        for shape in ((), (0,), (2, 0), (2, 3)):
            x = np.full(shape, -0., 'f4')
            graph = reflected.trace(input_tensor('x', shape))
            expected = (0 <= x, 0 >= x, 0 == x, 0 != x, x == 0, x != 0)
            for result, reference in zip(graph.interpret(x=x), expected):
                np.testing.assert_array_equal(result, reference)
        x = np.array([[False], [True]])
        y = np.array([[False, True]])
        graph = boolean_equal.trace(input_tensor('x', x.shape, 'bool'), input_tensor('y', y.shape, 'bool'))
        for result, reference in zip(graph.interpret(x=x, y=y), (x == y, x != y, True == x, False != x)):
            np.testing.assert_array_equal(result, reference)

    def test_runtime_control_and_invalid_contracts(self):
        x = input_tensor('x', (3,))
        graph = compare_control.trace(x, input_tensor('count', (), 'i32'))
        values = np.arange(3, dtype='f4')
        for count in (-1, 0, 1, 3):
            expected = values * .5**sum(i != 1 for i in range(count+1)) + (1 if count == 0 else 0)
            np.testing.assert_array_equal(graph.interpret(x=values, count=np.array(count, 'i4'))[0], expected)
        with self.assertRaisesRegex(TypeError, 'mixed dtypes'):
            x.eq(input_tensor('y', (3,), 'i32'))
        with self.assertRaisesRegex(TypeError, 'bool'):
            input_tensor('flag', (), 'bool') <= True
        @kernel
        def identity_test(a, b):
            return a is b
        with self.assertRaisesRegex(FrontendError, 'unsupported comparison'):
            identity_test.trace(x, x)

    def test_node_identity_and_equality_deduplication(self):
        x, y = input_tensor('x', (3,)), input_tensor('y', (3,))
        self.assertIs(x == x, True)
        self.assertIs(x == y, False)
        self.assertEqual(len({x: 1, y: 2}), 2)
        graph = common_subexpressions(Kernel('same', (x.eq(y), x.eq(y))))
        self.assertIs(graph.outputs[0], graph.outputs[1])

    def test_both_backends_all_engines_and_partition(self):
        compiler = offline_compiler()
        for dtype in ('i8', 'u8', 'i32', 'f16', 'bf16', 'f32', 'f64'):
            graph = compare.trace(input_tensor('x', (3, 35), dtype), input_tensor('y', (1, 35), dtype))
            schedules = [Schedule()]
            if dtype != 'f64': schedules.append(Schedule(matrix_engine='sve', tile=(1, 32, 1)))
            for schedule in schedules:
                for backend in ('llvm', 'c'):
                    source, _, _ = compiler._source(graph, backend, schedule, TARGET)
                    if backend == 'llvm':
                        self.assertIn('fcmp une' if dtype.startswith('f') or dtype == 'bf16' else 'icmp ne', source)
                        from llvmlite import binding
                        binding.parse_assembly(source).verify()
                    else:
                        self.assertTrue('!=' in source or 'svcmpne' in source)
        x, y = input_tensor('x', (5, 35)), input_tensor('y', (1, 35))
        plan = partition(Kernel('mask', select(x <= y, x, 0)),
                         Schedule(matrix_engine='sve', tile=(1, 32, 1), threads=2, task_rows=2))
        self.assertGreater(len(plan.tasks), 1)
        for graph, arrays, expected in matrix_comparison_cases():
            np.testing.assert_array_equal(graph.interpret(**arrays)[0], expected)
            for backend in ('llvm', 'c'):
                source, _, _ = compiler._source(graph, backend,
                    Schedule(matrix_engine='sme', tile=(16, 32, 32)), TARGET)
                self.assertTrue(source)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm execution')
class NativeComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temporary.name))/'comparisons')
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temporary.cleanup()

    def test_numeric_storage_types_tails_and_replay(self):
        cases = 0
        for dtype in ('i8', 'u8', 'i32', 'f16', 'bf16', 'f32', 'f64'):
            x, y = comparison_inputs(dtype)
            graph = compare.trace(input_tensor('x', x.shape, dtype), input_tensor('y', y.shape, dtype))
            schedules = [Schedule()]
            if dtype != 'f64': schedules.append(Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits//16, 1)))
            for schedule in schedules:
                for backend in ('llvm', 'c'):
                    exe = self.compiler.build(graph, backend=backend, schedule=schedule, target=self.target)
                    owners = [np.full(x.size+32, 165, 'u1') for _ in graph.outputs]
                    outputs = tuple(owner[16:-16].view('bool').reshape(x.shape) for owner in owners)
                    call = exe.prepare(x=x, y=y, outputs=outputs)
                    for _ in range(2):
                        for actual, expected in zip(call(), expected_comparisons(x, y)):
                            np.testing.assert_array_equal(actual, expected)
                        for owner in owners:
                            np.testing.assert_array_equal(owner[:16], 165)
                            np.testing.assert_array_equal(owner[-16:], 165)
                        y[:] = np.roll(y, 1, axis=-1)
                    cases += 1
        self.assertEqual(cases, 26)
        print('NATIVE_COMPARISONS_PASS', cases, flush=True)

    def test_source_jit_bool_runtime_control_empty_and_parallel(self):
        from aks import jit
        from aks.pool import NativePool
        for backend in ('llvm', 'c'):
            bool_op = jit(boolean_equal, compiler=self.compiler, target=self.target, backend=backend)
            x, y = np.array([[False], [True]]), np.array([[False, True]])
            for actual, expected in zip(bool_op(x, y), (x == y, x != y, True == x, False != x)):
                np.testing.assert_array_equal(actual, expected)
            control = jit(compare_control, compiler=self.compiler, target=self.target, backend=backend)
            values, count = np.arange(35, dtype='f4'), np.array(3, 'i4')
            np.testing.assert_array_equal(control(values, count), values/8)
            count[...] = 0
            np.testing.assert_array_equal(control(values, count), values/2+1)
            reflect = jit(reflected, compiler=self.compiler, target=self.target, backend=backend)
            for shape in ((), (2, 0)):
                values = np.full(shape, -0., 'f4')
                for actual, expected in zip(reflect(values), (0 <= values, 0 >= values, 0 == values,
                                                             0 != values, values == 0, values != 0)):
                    np.testing.assert_array_equal(actual, expected)
            x, y = comparison_inputs('f32')
            graph = compare.trace(input_tensor('x', x.shape), input_tensor('y', y.shape))
            with NativePool(2, compiler=self.compiler) as pool:
                exe = self.compiler.build(graph, backend=backend, target=self.target, pool=pool,
                    schedule=Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits//16, 1), threads=2, task_rows=2))
                for actual, expected in zip(exe.prepare_launch(x=x, y=y)(), expected_comparisons(x, y)):
                    np.testing.assert_array_equal(actual, expected)
            print('NATIVE_COMPARISON_SOURCE_PASS', backend, flush=True)

    def test_sme_fused_comparison_epilogues(self):
        for index, (graph, arrays, expected) in enumerate(matrix_comparison_cases()):
            for backend in ('llvm', 'c'):
                exe = self.compiler.build(graph, backend=backend, target=self.target,
                    schedule=Schedule(matrix_engine='sme', tile=(self.target.sme_bits//32, self.target.sme_bits//16, 32)))
                np.testing.assert_array_equal(exe(**arrays)[0], expected)
                print('NATIVE_COMPARISON_SME_PASS', backend, index, flush=True)


if __name__ == '__main__': unittest.main()
