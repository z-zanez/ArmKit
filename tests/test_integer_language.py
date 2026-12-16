"""Fixed-width index arithmetic against independent Python integer references."""

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, arange, input_tensor, jit, kernel, select
from aks.partition import partition
from test_auto_schedule import TARGET, offline_compiler


@kernel
def integer_program(a, b):
    return a // b, a % b, a & b, a | b, a ^ b, ~a, a << b, a >> b


@kernel
def ring_take(x, offset):
    positions = (arange(x.shape[0]) + offset) % x.shape[0]
    return x.gather(positions)


@kernel
def integer_control(x, count):
    value = x
    for i in range(count):
        if (i & 1) == 0:
            value = (value << 1) ^ i
        else:
            value = value // -3 + value % 5
    return value


def control_reference(x, count):
    values = [int(v) for v in x]
    for i in range(count):
        values = [wrap(((v << 1) ^ i) if i % 2 == 0 else v // -3 + v % 5, x.dtype) for v in values]
    return np.asarray(values, x.dtype)


def matrix_case():
    a = np.arange(85, dtype='f4').reshape(17, 5)/32
    b = np.arange(175, dtype='f4').reshape(5, 35)/32
    ids = np.arange(-17, 18, dtype='i4')[None, :]
    left, right = input_tensor('a', a.shape), input_tensor('b', b.shape)
    index = input_tensor('index', ids.shape, 'i32')
    product = left @ right
    result = select(((index // 3) ^ (index % 5)) > 0, product, -1.)
    expected = np.where(((ids // 3) ^ (ids % 5)) > 0, a @ b, -1.)
    return Kernel('integer_epilogue', (result, product)), dict(a=a, b=b, index=ids), (expected, a @ b)


def wrap(value, dtype):
    info = np.iinfo(dtype)
    value %= 1 << info.bits
    return value - (1 << info.bits) if info.min < 0 and value > info.max else value


def reference(a, b):
    left, right = np.broadcast_arrays(a, b)
    dtype = a.dtype
    results = [[] for _ in range(8)]
    for x, y in zip(left.flat, right.flat):
        x, y = int(x), int(y)
        shift = y & (np.iinfo(dtype).bits - 1)
        values = (x // y if y else 0, x % y if y else x, x & y, x | y, x ^ y,
                  ~x, x << shift, x >> shift)
        for output, value in zip(results, values): output.append(wrap(value, dtype))
    outputs = [np.asarray(value, dtype=dtype).reshape(left.shape) for value in results]
    outputs[5] = np.asarray([wrap(~int(x), dtype) for x in a.flat], dtype=dtype).reshape(a.shape)
    return tuple(outputs)


def cases(dtype):
    info = np.iinfo(dtype)
    boundaries = [info.min, info.min + 1, info.max, info.max - 1, 0, 1, 7, 8, 31, 32]
    if info.min < 0: boundaries += [-1, -2, -7, -8, -31, -32]
    return np.array(boundaries, dtype=dtype)[:, None], np.array(boundaries, dtype=dtype)[None, :]


class IntegerLanguageTests(unittest.TestCase):
    def test_boundary_broadcast_and_serialization(self):
        for dtype in ('i8', 'u8', 'i32'):
            a, b = cases({'i8': 'i1', 'u8': 'u1', 'i32': 'i4'}[dtype])
            graph = integer_program.trace(input_tensor('a', a.shape, dtype), input_tensor('b', b.shape, dtype))
            for candidate in (graph, Kernel.from_json(graph.to_json())):
                for actual, expected in zip(candidate.interpret(a=a, b=b), reference(a, b)):
                    np.testing.assert_array_equal(actual, expected)

    def test_all_int8_pairs(self):
        for dtype in ('i1', 'u1'):
            info = np.iinfo(dtype)
            a = np.arange(info.min, info.max + 1, dtype=dtype)[:, None]
            b = a.T
            kind = 'i8' if dtype == 'i1' else 'u8'
            graph = integer_program.trace(input_tensor('a', a.shape, kind), input_tensor('b', b.shape, kind))
            for actual, expected in zip(graph.interpret(a=a, b=b), reference(a, b)):
                np.testing.assert_array_equal(actual, expected)

    def test_dtype_guards_boolean_unchanged_and_reflected(self):
        import operator
        for dtype in ('f16', 'bf16', 'f32', 'f64', 'bool'):
            x = input_tensor('x', (5,), dtype)
            for op in (operator.floordiv, operator.mod, operator.lshift, operator.rshift):
                with self.assertRaises(TypeError): op(x, x)
            if dtype != 'bool':
                for op in (operator.and_, operator.or_, operator.xor):
                    with self.assertRaises(TypeError): op(x, x)
                with self.assertRaises(TypeError): ~x
        boolean = input_tensor('mask', (2,), 'bool')
        np.testing.assert_array_equal(Kernel('bools', ~(boolean ^ False)).interpret(mask=np.array([True, False]))[0], [False, True])
        x = input_tensor('x', (3,), 'i32')
        graph = Kernel('reflected', (3 // x, 3 % x, 3 & x, 3 | x, 3 ^ x, 3 << x, 3 >> x))
        values = np.array([-1, 0, 2], 'i4')
        expected = reference(np.full(3, 3, 'i4'), values)
        for actual, wanted in zip(graph.interpret(x=values), expected[:5] + expected[6:]):
            np.testing.assert_array_equal(actual, wanted)
        with self.assertRaises(TypeError): x % input_tensor('other', (), 'i8')
        with self.assertRaises(TypeError): x & True
        with self.assertRaises(TypeError): x << False
        from aks.ir import Tensor
        from aks.types import TensorType
        for op, dtype in (('logical_not', 'i32'), ('bit_not', 'bool')):
            operand = input_tensor('bad', (), dtype)
            with self.assertRaises(TypeError): Kernel('invalid', Tensor(op, TensorType((), dtype), (operand,)))

    def test_partition_ring_and_empty(self):
        for length in (0, 1, 35):
            graph = ring_take.trace(input_tensor('x', (length,), 'i32'), input_tensor('offset', (), 'i32'))
            values = np.arange(length, dtype='i4')[::-1]
            for offset in (-42, 0, 31):
                bindings = dict(x=values, offset=np.array(offset, 'i4'))
                expected = np.array([values[(i + offset) % length] for i in range(length)], 'i4')
                np.testing.assert_array_equal(graph.interpret(**bindings)[0], expected)
                plan = partition(graph, Schedule(threads=2, task_rows=8))
                actual = np.empty(length, 'i4')
                for task in plan.tasks: plan.output_view(actual, task)[...] = task.kernel.interpret(**task.bind(bindings))[0]
                np.testing.assert_array_equal(actual, expected)

    def test_codegen_verification(self):
        compiler = offline_compiler()
        for dtype in ('i8', 'u8', 'i32'):
            graph = integer_program.trace(input_tensor('a', (3, 1), dtype), input_tensor('b', (1, 35), dtype))
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                for backend in ('llvm', 'c'):
                    source, _, _ = compiler._source(graph, backend, schedule, TARGET)
                    if backend == 'llvm':
                        from llvmlite import binding
                        binding.parse_assembly(source).verify()
                        self.assertIn('sdiv', source)
                        self.assertNotIn('fdiv', source)
                    elif schedule.matrix_engine == 'sve':
                        self.assertIn('svdiv_s32_x', source)
                        self.assertIn('svasr_s32_x', source)

    def test_control_flow_and_sme_row_fusion(self):
        compiler = offline_compiler()
        graph = integer_control.trace(input_tensor('x', (35,), 'i32'), input_tensor('count', (), 'i32'))
        values = np.arange(-17, 18, dtype='i4')
        for count in (0, 1, 5):
            np.testing.assert_array_equal(graph.interpret(x=values, count=np.array(count, 'i4'))[0], control_reference(values, count))
        matrix, bindings, expected = matrix_case()
        for actual, wanted in zip(matrix.interpret(**bindings), expected): np.testing.assert_array_equal(actual, wanted)
        for candidate, schedule in ((graph, Schedule()), (graph, Schedule(matrix_engine='sve', tile=(1, 32, 1))),
                                    (matrix, Schedule(matrix_engine='sme', tile=(16, 32, 32)))):
            for backend in ('llvm', 'c'):
                source, _, _ = compiler._source(candidate, backend, schedule, TARGET)
                if backend == 'llvm':
                    from llvmlite import binding
                    binding.parse_assembly(source).verify()


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm execution')
class NativeIntegerLanguageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temporary.name))/'integers')
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temporary.cleanup()

    def test_boundaries_and_tail(self):
        for dtype, numpy_dtype in (('i8', 'i1'), ('u8', 'u1'), ('i32', 'i4')):
            a, b = cases(numpy_dtype)
            b = np.resize(b, (1, 35))[:, ::-1]
            graph = integer_program.trace(input_tensor('a', a.shape, dtype), input_tensor('b', b.shape, dtype))
            expected = reference(a, b)
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits//16, 1))):
                for backend in ('llvm', 'c'):
                    executable = self.compiler.build(graph, schedule=schedule, backend=backend, target=self.target)
                    for actual, wanted in zip(executable(a=a, b=b), expected): np.testing.assert_array_equal(actual, wanted)
                    print('NATIVE_INTEGER_BOUNDARIES_PASS', dtype, schedule.matrix_engine, backend, flush=True)

    def test_jit_parallel_export_and_replay(self):
        from aks import OperatorBundle
        from aks.pool import NativePool
        for backend in ('llvm', 'c'):
            for length in (0, 1, 35):
                function = jit(ring_take, compiler=self.compiler, target=self.target, backend=backend)
                x, offset = np.arange(length, dtype='i4')[::-1], np.array(-42, 'i4')
                compiled = function.compile(x, offset)
                call = compiled.prepare(x, offset)
                for shift in (-42, 0, 31):
                    offset[...] = shift
                    expected = np.array([x[(i + shift) % length] for i in range(length)], 'i4')
                    np.testing.assert_array_equal(call(), expected)
                with tempfile.TemporaryDirectory() as directory:
                    compiled.export(Path(directory)/'operator')
                    loaded = OperatorBundle(Path(directory)/'operator').load()
                    _, arrays, _ = compiled.function._bind((x, offset), {})
                    np.testing.assert_array_equal(loaded(**{name: arrays[name] for name in compiled.input_names})[0], expected)
                with NativePool(2, compiler=self.compiler) as pool:
                    function = jit(ring_take, compiler=self.compiler, target=self.target, backend=backend, pool=pool,
                        schedule=Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits//16, 1), threads=2, task_rows=8))
                    np.testing.assert_array_equal(function(x, offset), expected)
            print('NATIVE_INTEGER_SOURCE_PASS', backend, flush=True)

    def test_control_and_sme(self):
        values = np.arange(-17, 18, dtype='i4')
        control = integer_control.trace(input_tensor('x', values.shape, 'i32'), input_tensor('count', (), 'i32'))
        matrix, bindings, expected = matrix_case()
        for backend in ('llvm', 'c'):
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits//16, 1))):
                executable = self.compiler.build(control, schedule=schedule, backend=backend, target=self.target)
                for count in (0, 1, 5):
                    np.testing.assert_array_equal(executable(x=values, count=np.array(count, 'i4'))[0], control_reference(values, count))
            executable = self.compiler.build(matrix, backend=backend, target=self.target,
                schedule=Schedule(matrix_engine='sme', tile=(self.target.sme_bits//32, self.target.sme_bits//16, 32)))
            for actual, wanted in zip(executable(**bindings), expected): np.testing.assert_array_equal(actual, wanted)
            print('NATIVE_INTEGER_CONTROL_SME_PASS', backend, flush=True)


if __name__ == '__main__': unittest.main()
