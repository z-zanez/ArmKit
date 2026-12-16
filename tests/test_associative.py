"""Custom reductions/scans preserve tuple states and operand order."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import aks
from aks import Kernel, Schedule, associative_scan, input_tensor, kernel, reduce, select
from aks.arm import lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from test_auto_schedule import TARGET


@kernel
def add(left, right):
    return left + right


@kernel
def affine(left_scale, left_bias, right_scale, right_bias):
    return left_scale * right_scale, left_bias * right_scale + right_bias


@kernel
def choose(left_value, left_index, right_value, right_index):
    prefer_left = (left_value > right_value) | ((left_value == right_value) & (left_index < right_index))
    return select(prefer_left, left_value, right_value), select(prefer_left, left_index, right_index)


@kernel
def scalar_source(x):
    return aks.reduce(x, 1, add), aks.associative_scan(x, 1, add)


@kernel
def pair_source(scale, bias):
    return reduce((scale, bias), 1, affine), associative_scan((scale, bias), 1, affine, reverse=True)


@kernel
def winner_source(x, indices):
    return reduce((x, indices), 1, choose), associative_scan((x, indices), 1, choose)


@kernel
def invalid_dtype(left, right):
    return (left + right).cast('f32')


@kernel
def invalid_effect(left, right):
    assert left >= 0
    return left + right


@kernel
def invalid_shape(left, right):
    return (left + right).expand_dims(0)


def affine_reference(scale, bias, axis, reverse=False):
    a, b = np.moveaxis(scale, axis, -1), np.moveaxis(bias, axis, -1)
    if reverse:
        a, b = a[..., ::-1], b[..., ::-1]
    out_a, out_b = a.copy(), b.copy()
    for i in range(1, a.shape[-1]):
        out_a[..., i] = out_a[..., i-1] * a[..., i]
        out_b[..., i] = out_b[..., i-1] * a[..., i] + b[..., i]
    if reverse:
        out_a, out_b = out_a[..., ::-1], out_b[..., ::-1]
    return np.moveaxis(out_a, -1, axis), np.moveaxis(out_b, -1, axis)


class AssociativeTests(unittest.TestCase):
    def test_reduction_and_scan_shapes_axes_tails(self):
        for extent in (1, 2, 3, 7, 16, 17):
            data = np.arange(2*extent*3, dtype='i4').reshape(2, extent, 3) % 9 - 4
            x = input_tensor('x', data.shape, 'i32')
            for axis in range(3):
                for keep in (False, True):
                    result = reduce(x, axis-3, add, keepdims=keep)
                    k = Kernel('custom_reduce', result)
                    np.testing.assert_array_equal(k.interpret(x=data)[0], data.sum(axis, keepdims=keep, dtype='i4'))
                    self.assertEqual(Kernel.from_json(k.to_json()).digest, k.digest)
                for reverse in (False, True):
                    k = Kernel('custom_scan', associative_scan(x, axis, add, reverse=reverse))
                    expected = np.cumsum(np.flip(data, axis) if reverse else data, axis=axis, dtype='i4')
                    if reverse:
                        expected = np.flip(expected, axis)
                    np.testing.assert_array_equal(k.interpret(x=data)[0], expected)
                    self.assertEqual(Kernel.from_json(k.to_json()).digest, k.digest)

    def test_noncommutative_tuple_combiner_and_reversed_scan(self):
        rng = np.random.default_rng(191)
        shape = (2, 7, 3)
        a, b = rng.integers(0, 2, shape, dtype='i4'), rng.integers(-3, 4, shape, dtype='i4')
        values = input_tensor('a', shape, 'i32'), input_tensor('b', shape, 'i32')
        for axis in range(3):
            for reverse in (False, True):
                expected = affine_reference(a, b, axis, reverse)
                outputs = associative_scan(values, axis, affine, reverse=reverse)
                actual = Kernel('affine_prefix', outputs).interpret(a=a, b=b)
                for found, wanted in zip(actual, expected):
                    np.testing.assert_array_equal(found, wanted)
            actual = Kernel('affine_reduce', reduce(values, axis, affine)).interpret(a=a, b=b)
            expected = affine_reference(a, b, axis)
            for found, wanted in zip(actual, expected):
                np.testing.assert_array_equal(found, np.take(wanted, -1, axis=axis))

    def test_mixed_state_and_source_frontend(self):
        data = np.array([[3., 2., 3., 0., 1.], [1., 1., 1., 1., 1.]], 'f4')
        indices = np.broadcast_to(np.arange(5, dtype='i4'), data.shape)
        x, i = input_tensor('x', data.shape), input_tensor('i', data.shape, 'i32')
        actual = Kernel('custom_argmax', reduce((x, i), 1, choose)).interpret(x=data, i=indices)
        np.testing.assert_array_equal(actual[0], data.max(1))
        np.testing.assert_array_equal(actual[1], data.argmax(1))
        k = scalar_source.trace(input_tensor('x', data.shape, 'i32'))
        actual = k.interpret(x=data.astype('i4'))
        np.testing.assert_array_equal(actual[0], data.sum(1).astype('i4'))
        np.testing.assert_array_equal(actual[1], np.cumsum(data, 1).astype('i4'))

    def test_empty_scan_empty_rows_and_dtype_preservation(self):
        for shape, axis in (((0,), 0), ((3, 0), 1), ((0, 5), 1)):
            x = input_tensor('x', shape, 'i32')
            for reverse in (False, True):
                node = associative_scan(x, axis, add, reverse=reverse)
                self.assertEqual(node.shape, shape)
                self.assertEqual(Kernel('empty', node).interpret(x=np.empty(shape, 'i4'))[0].shape, shape)
        for dtype, numpy_dtype in (('i8', 'i1'), ('u8', 'u1'), ('i32', 'i4'), ('f16', 'f2'), ('f32', 'f4'), ('f64', 'f8')):
            data = np.full((2, 7), 100, numpy_dtype)
            x = input_tensor('x', data.shape, dtype)
            out = reduce(x, 1, add)
            self.assertEqual(out.dtype, x.dtype)
            np.testing.assert_array_equal(Kernel('dtype', out).interpret(x=data)[0], data.sum(1, dtype=numpy_dtype))

    def test_floating_tree_order_is_explicit(self):
        x = input_tensor('x', (4,))
        values = np.array([1.e20, 1., -1.e20, 1.], 'f4')
        result = Kernel('tree_order', reduce(x, 0, add)).interpret(x=values)[0]
        self.assertEqual(float(result), 0.)
        ordered = Kernel('ordered', x.sum()).interpret(x=values)[0]
        self.assertEqual(float(ordered), 1.)

    def test_reject_invalid_contracts_even_for_singletons(self):
        x = input_tensor('x', (1,), 'i32')
        for operation in (reduce, associative_scan):
            for invalid in (invalid_dtype, invalid_shape, invalid_effect):
                with self.assertRaises((TypeError, ValueError)):
                    operation(x, 0, invalid)
            with self.assertRaises(TypeError):
                operation(x, 0, lambda a, b: a+b)
            with self.assertRaises(ValueError):
                operation((x, input_tensor('y', (2,), 'i32')), 0, affine)
            with self.assertRaises(ValueError):
                operation(input_tensor('x', ('N',), 'i32'), 0, add)
            with self.assertRaises(ValueError):
                operation(x, True, add)
        with self.assertRaises(ValueError):
            reduce(input_tensor('x', (0,), 'i32'), 0, add)
        with self.assertRaises(TypeError):
            reduce((x,), 0, add)

    def test_both_emitters_use_existing_vector_lowering(self):
        x = input_tensor('x', (3, 17), 'i32')
        k = scalar_source.trace(x)
        program = lower_sve(k, Schedule(matrix_engine='sve', tile=(1, 32, 1)), TARGET)
        for emitter in (ArmCEmitter, ArmLLVMEmitter):
            source = emitter().emit(program)
            self.assertNotIn('cblas', source)
            self.assertGreater(len(source), 100)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled Arm execution')
class NativeAssociativeTests(unittest.TestCase):
    def test_mixed_float_index_state(self):
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'associative-mixed'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'kernels')
        for backend in ('c', 'llvm'):
            x = (np.arange(51, dtype='f4').reshape(3, 17) % 7)[:, ::-1]
            indices = np.asfortranarray(np.broadcast_to(np.arange(17, dtype='i4'), x.shape))
            def check(actual):
                np.testing.assert_array_equal(actual[0][0], x.max(1))
                np.testing.assert_array_equal(actual[0][1], x.argmax(1))
                np.testing.assert_array_equal(actual[1][0], np.maximum.accumulate(x, axis=1))
                for i in range(17):
                    np.testing.assert_array_equal(actual[1][1][:, i], x[:, :i+1].argmax(1))
            with aks.jit(winner_source, compiler=compiler, backend=backend) as function:
                with function.prepare(x, indices) as call:
                    check(call())
                    path = call.export(root / (backend + '-bundle'))
                x[...] = 0
                with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('compiled on reload')):
                    with aks.load_function(path) as loaded:
                        check(loaded(x, indices))
            print('ASSOCIATIVE_MIXED_NATIVE_PASS', backend, flush=True)

    def test_default_source_prepare_and_compiler_free_reload(self):
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'associative'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'kernels')
        rng = np.random.default_rng(317)
        for backend in ('c', 'llvm'):
            for pair in (False, True):
                name = backend + ('-pair' if pair else '-scalar')
                arrays = (rng.integers(0, 2, (3, 17), dtype='i4')[:, ::-1],
                          np.asfortranarray(rng.integers(-4, 5, (3, 17), dtype='i4')))
                args = arrays if pair else arrays[:1]
                def check(actual):
                    if pair:
                        forward = affine_reference(*arrays, 1)
                        expected = (tuple(v[:, -1] for v in forward), affine_reference(*arrays, 1, reverse=True))
                        for result_group, expected_group in zip(actual, expected):
                            for result, reference in zip(result_group, expected_group):
                                np.testing.assert_array_equal(result, reference)
                    else:
                        np.testing.assert_array_equal(actual[0], arrays[0].sum(1, dtype='i4'))
                        np.testing.assert_array_equal(actual[1], np.cumsum(arrays[0], 1, dtype='i4'))
                with aks.jit(pair_source if pair else scalar_source, compiler=compiler, backend=backend) as function:
                    with function.prepare(*args) as call:
                        check(call())
                        path = call.export(root / (name + '-bundle'))
                        arrays[0][...] = 1
                        check(call())
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('compiled on reload')):
                        with aks.load_function(path) as loaded:
                            check(loaded(*args))
                print('ASSOCIATIVE_NATIVE_PASS', name, flush=True)


if __name__ == '__main__':
    unittest.main()
