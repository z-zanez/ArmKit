"""Shared integer lane accumulation preserves exact modular reductions."""
from contextlib import contextmanager
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import DType, Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from test_sve_axis_reduction import instructions


@contextmanager
def preceding_reductions():
    with patch('aks.sve_integer_reduce.register_accumulation', return_value=False):
        yield


def graph(shape, dtype, axis=-1, kind='group'):
    x = input_tensor('x', shape, dtype)
    source = (x.cast('i32') * 3 + 7) if kind == 'expression' else x
    ops = ('sum', 'max', 'min') if kind in ('group', 'expression') else (kind,)
    return Kernel('integer_accumulation', tuple(getattr(source, op)(axis, index == 1)
                                               for index, op in enumerate(ops)))


def values(shape, dtype, layout='contiguous'):
    limits = np.iinfo(DType(dtype).numpy_name)
    raw = np.resize(np.array([limits.min, limits.max, 0, 1, limits.max, limits.min + 1],
                            dtype=DType(dtype).numpy_name), shape)
    if layout == 'reversed':
        return np.ascontiguousarray(raw[..., ::-1])[..., ::-1]
    if layout == 'fortran':
        return np.asfortranarray(raw)
    if layout == 'strided':
        backing = np.zeros((*shape[:-1], shape[-1] * 2), raw.dtype)
        backing[..., ::2] = raw
        return backing[..., ::2]
    if layout != 'contiguous': raise ValueError(layout)
    return raw


def reference(array, axis, kind):
    source = (array.astype('i4') * np.int32(3) + np.int32(7)) if kind == 'expression' else array
    limits = np.iinfo(source.dtype)
    ops = ('sum', 'max', 'min') if kind in ('group', 'expression') else (kind,)
    return tuple(source.sum(axis, keepdims=index == 1, dtype='i8').astype('i4') if op == 'sum' else
        getattr(source, op)(axis, keepdims=index == 1, initial=limits.min if op == 'max' else limits.max)
        for index, op in enumerate(ops))


def source_sum(x):
    return x.sum(1)


class IntegerAccumulationTests(unittest.TestCase):
    def test_llvm_integer_comparisons_mask_inactive_lanes(self):
        from llvmlite import binding
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1))
        for op in ('lt', 'le', 'gt', 'ge', 'eq', 'ne'):
            program = lower_sve(graph((3, 17), 'i32', kind='min'), schedule, target)
            compares = [i for i in instructions(program.body) if i.op == 'arm_integer_lt']
            self.assertTrue(compares)
            for ins in compares:
                ins.op = 'arm_integer_' + op
            source = VectorLLVMEmitter().emit(program)
            binding.parse_assembly(source).verify()
            for ins in compares:
                self.assertIn(f'%{ins.result.name} = and <vscale x 4 x i1>', source)

    def test_horizontal_reduction_is_outside_vector_loop(self):
        from llvmlite import binding
        for bits in (128, 384, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = Schedule(matrix_engine='sve', tile=(1, bits // 16, 1))
            for dtype in ('i8', 'u8', 'i32'):
                for kind in ('sum', 'max', 'min', 'group', 'expression'):
                    kernel = graph((3, bits // 32 * 2 + 1), dtype, kind=kind)
                    program = lower_sve(kernel, schedule, target)
                    loops = [i for i in instructions(program.body) if i.op == 'reduce_group'
                             and all(acc.dtype == 'vi32' for acc in i.attrs['accs'])]
                    self.assertTrue(loops)
                    for loop in loops:
                        self.assertFalse(any(i.op.startswith('arm_horizontal_') for i in instructions(loop.body)))
                    self.assertEqual(sum(i.op.startswith('arm_horizontal_') for i in instructions(program.body)),
                                     len(kernel.outputs))
                    VectorCEmitter().emit(program)
                    binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()

    def test_short_and_fp32_sources_remain_identical(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1))
        for dtype in ('i8', 'u8', 'i32', 'f32'):
            for length in ((0, 1, 15, 16) if dtype != 'f32' else (1, 17, 257)):
                for kind in ('sum', 'group'):
                    kernel = graph((3, length), dtype, kind=kind)
                    new = lower_sve(kernel, schedule, target)
                    with preceding_reductions(): old = lower_sve(kernel, schedule, target)
                    self.assertEqual(new.workspace_bytes, old.workspace_bytes)
                    for emitter in (VectorCEmitter, VectorLLVMEmitter):
                        self.assertEqual(emitter().emit(new), emitter().emit(old))

    def test_independent_oracles(self):
        for dtype in ('i8', 'u8', 'i32'):
            for length in (0, 1, 15, 16, 17, 31, 32, 33, 513):
                for kind in ('sum', 'max', 'min', 'group', 'expression'):
                    array = values((3, length), dtype)
                    kernel = graph(array.shape, dtype, kind=kind)
                    for actual, expected in zip(kernel.interpret(x=array), reference(array, -1, kind)):
                        np.testing.assert_array_equal(actual, expected)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled SVE execution required')
class NativeIntegerAccumulationTests(unittest.TestCase):
    def test_nonzero_extrema_across_partial_vectors(self):
        from aks.runtime import Compiler
        backend = os.environ['AKS_INTEGER_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'integer-tail-extrema'
        compiler = Compiler(cache_dir=root / 'cache')
        lanes = Target.host().sve_bits // 32
        schedule = Schedule(matrix_engine='sve', tile=(1, lanes * 2, 1))
        for dtype in ('i8', 'u8', 'i32'):
            for length in (lanes - 1, lanes, lanes + 1, lanes * 2 - 1, lanes * 2 + 1):
                for kind in ('min', 'max', 'group', 'expression'):
                    kernel = graph((3, length), dtype, kind=kind)
                    exe = compiler.build(kernel, backend=backend, schedule=schedule)
                    for sign in ((1,) if dtype == 'u8' else (1, -1)):
                        raw = ((np.arange(3 * length).reshape(3, length) % 13 + 3) * sign).astype(DType(dtype).numpy_name)
                        for array in (raw, raw[:, ::-1], np.asfortranarray(raw)):
                            with self.subTest(dtype=dtype, length=length, kind=kind, sign=sign,
                                              strides=array.strides):
                                for actual, wanted in zip(exe(x=array), reference(array, 1, kind)):
                                    np.testing.assert_array_equal(actual, wanted)

    def test_default_jit_and_compiler_free_deployment(self):
        from aks import jit, load_function
        from aks.runtime import Compiler
        backend = os.environ['AKS_INTEGER_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'integer-deployment'
        compiler = Compiler(cache_dir=root / 'cache')
        array = values((7, 1025), 'i32')
        expected, = reference(array, 1, 'sum')
        with jit(source_sum, compiler=compiler, backend=backend) as fn:
            np.testing.assert_array_equal(fn(array), expected)
            with fn.prepare(array) as call:
                np.testing.assert_array_equal(call(), expected)
                bundle = call.export(root / 'bundle')
        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('compiled exported kernel')):
            with load_function(bundle) as loaded:
                np.testing.assert_array_equal(loaded(array), expected)

    def test_types_tails_layouts_and_replay(self):
        from aks.runtime import Compiler
        backend = os.environ['AKS_INTEGER_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'integer-accumulation'
        compiler = Compiler(cache_dir=root / 'cache')
        schedule = Schedule(matrix_engine='sve', tile=(1, Target.host().sve_bits // 16, 1))
        for dtype in ('i8', 'u8', 'i32'):
            for length in (0, 1, 15, 16, 17, 31, 32, 33, 513):
                for kind in ('sum', 'group', 'expression'):
                    kernel = graph((3, length), dtype, kind=kind)
                    exe = compiler.build(kernel, backend=backend, schedule=schedule)
                    for layout in ('contiguous', 'reversed', 'strided'):
                        array = values((3, length), dtype, layout)
                        expected = reference(array, -1, kind)
                        workspace = np.full(exe.workspace_bytes + 128, 165, 'u1')
                        guards = [np.full(int(np.prod(n.shape)) + 32, 1, n.dtype.numpy_name) for n in kernel.outputs]
                        out = tuple(g[16:-16].reshape(n.shape) for n, g in zip(kernel.outputs, guards))
                        call = exe.native(compiler).prepare(x=array, outputs=out, workspace=workspace[64:-64])
                        for _ in range(2):
                            for actual, wanted in zip(call(), expected): np.testing.assert_array_equal(actual, wanted)
                        for guard in guards:
                            np.testing.assert_array_equal(guard[:16], 1)
                            np.testing.assert_array_equal(guard[-16:], 1)
                        np.testing.assert_array_equal(workspace[:64], 165)
                        np.testing.assert_array_equal(workspace[-64:], 165)
            kernel = graph((33, 7), dtype, axis=0)
            exe = compiler.build(kernel, backend=backend, schedule=schedule)
            for layout in ('contiguous', 'fortran', 'reversed'):
                array = values((33, 7), dtype, layout)
                for actual, wanted in zip(exe(x=array), reference(array, 0, 'group')):
                    np.testing.assert_array_equal(actual, wanted)


if __name__ == '__main__': unittest.main()
