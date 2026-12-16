import ctypes
import json
import mmap
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, select
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower


def block_quantization(x):
    blocked = x.reshape(2, 4, 3, 5)
    maximum = blocked.abs().max(3, keepdims=True).max(1, keepdims=True)
    scale = select(maximum > 0, maximum / 127., 1.)
    q = (blocked / scale).cast('i8', rounding='nearest_even', saturate=True)
    return Kernel('block_quantization', (q.reshape(8, 15), scale.squeeze(3).squeeze(1),
                  (q.cast('f32') * scale).reshape(8, 15)))


class ShapeTests(unittest.TestCase):
    def test_shapes_inference_and_diagnostics(self):
        x = input_tensor('x', (2, 3, 4))
        self.assertEqual(x.reshape(6, -1).shape, (6, 4))
        self.assertEqual(x.expand_dims(-1).squeeze(-1).shape, x.shape)
        self.assertEqual(input_tensor('one', (1, 1)).squeeze().shape, ())
        for shape in ((5, 5), (-1, -1), (0, -1), (5, -1), (True, 24), (-2, 12)):
            with self.assertRaises(ValueError): x.reshape(shape)
        with self.assertRaises(ValueError): x.expand_dims(4)
        with self.assertRaises(ValueError): x.expand_dims(True)
        with self.assertRaises(ValueError): x.squeeze(1)
        with self.assertRaises(ValueError): x.broadcast_to(3, 4)
        with self.assertRaises(ValueError): x.broadcast_to(2, 4, 4)
        self.assertEqual(input_tensor('empty', (0, 3)).reshape(-1, 3).shape, (0, 3))

    def test_symbolic_roundtrip_and_specialization(self):
        x = input_tensor('x', ('M', 'N'))
        result = x.expand_dims(1).broadcast_to('M', 2, 'N').reshape('M', 2, 'N')
        kernel = Kernel('symbolic', result)
        self.assertEqual(Kernel.from_json(kernel.to_json()).digest, kernel.digest)
        self.assertEqual(kernel.specialize({'M': 3, 'N': 5}).outputs[0].shape, (3, 2, 5))
        with self.assertRaises(ValueError): x.reshape(-1)
        with self.assertRaises(ValueError): Kernel('wrong', x.reshape(3, 4)).specialize({'M': 3, 'N': 5})
        with self.assertRaises(ValueError): x.expand_dims(1).squeeze(0)
        record = Kernel('one', input_tensor('one', (2, 3)).reshape(3, 2)).to_dict()
        record['nodes'][-1]['attrs']['shape'] = [2, 3]
        with self.assertRaises(ValueError): Kernel.from_json(json.dumps(record))

    def test_reference_layout_and_owned_outputs(self):
        x = input_tensor('x', (2, 3, 4))
        y = x.transpose(2, 0, 1).reshape(4, 6)
        kernel = Kernel('layout', (y, y.expand_dims(0).broadcast_to(3, 4, 6)))
        values = np.arange(48, dtype=np.float32).reshape(2, 3, 8)[:, ::-1, ::-2]
        expected = values.transpose(2, 0, 1).reshape(4, 6)
        actual = kernel.interpret(x=values)
        np.testing.assert_array_equal(actual[0], expected)
        np.testing.assert_array_equal(actual[1], np.broadcast_to(expected, (3, 4, 6)))
        for output in actual:
            self.assertFalse(np.shares_memory(output, values))
            self.assertTrue(output.flags.c_contiguous)

    def test_independent_emitters(self):
        x = input_tensor('x', (3, 5))
        kernel = Kernel('crossing', x.T.reshape(15))
        program = lower(kernel)
        self.assertIn('aks_kernel', CEmitter().emit(program))
        self.assertIn('define i32 @aks_kernel', LLVMEmitter().emit(program))
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 32, 1)), target)
        self.assertEqual(program.workspace_bytes, 0)
        self.assertIn('svptest_any', VectorCEmitter().emit(program))
        self.assertIn('phi float', VectorLLVMEmitter().emit(program))
        program = lower_sve(block_quantization(input_tensor('x', (8, 15))),
                            Schedule(matrix_engine='sve', tile=(1, 32, 1)), target)
        for text in (VectorCEmitter().emit(program), VectorLLVMEmitter().emit(program)):
            self.assertNotIn('cblas', text)

    def test_block_quantization_reference(self):
        values = np.random.default_rng(53).normal(size=(8, 15)).astype(np.float32)
        values[:4, :5] = 0
        q, scales, restored = block_quantization(input_tensor('x', (8, 15))).interpret(x=values)
        for row in range(2):
            for col in range(3):
                block = values[row*4:(row+1)*4, col*5:(col+1)*5]
                maximum = np.abs(block).max()
                scale = maximum / np.float32(127) if maximum > 0 else np.float32(1)
                self.assertEqual(scales[row, col], scale)
                quantized = np.rint(block / scale).astype(np.int8)
                np.testing.assert_array_equal(q[row*4:(row+1)*4, col*5:(col+1)*5], quantized)
                np.testing.assert_array_equal(restored[row*4:(row+1)*4, col*5:(col+1)*5], quantized.astype(np.float32) * scale)

    def test_computed_transpose_sve_dispatch(self):
        x = input_tensor('x', (3, 19))
        kernels = (Kernel('computed_transpose', (x + 1).T),
                   Kernel('nested_computed_transpose', ((x * 2).T + 1).T))
        values = np.arange(57, dtype='f4').reshape(3, 19)
        for graph, expected in zip(kernels, ((values + 1).T, values * 2 + 1)):
            np.testing.assert_array_equal(graph.interpret(x=values)[0], expected)
        for bits in (128, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            for graph in kernels:
                program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, bits // 32, 1)), target)
                for emitter in (VectorCEmitter, VectorLLVMEmitter):
                    self.assertIn('aks_kernel', emitter().emit(program))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated SVE machine')
class NativeShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get('AKS_TEST_ARTIFACTS')
        cls.compiler = Compiler(cache_dir=str(Path(retained) / 'shapes') if retained else cls.temporary.name)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temporary.cleanup()

    def check(self, kernel, arrays, engines=('scalar', 'sve'), vectors=2):
        expected = kernel.interpret(**arrays)
        executables = []
        originals = {name: value.copy() for name, value in arrays.items()}
        for engine in engines:
            schedule = Schedule() if engine == 'scalar' else Schedule(matrix_engine='sve', tile=(2, self.target.sve_bits // 32 * vectors, 1))
            for backend in ('c', 'llvm'):
                executable = self.compiler.build(kernel.bind(arrays), schedule=schedule, backend=backend)
                for actual, reference in zip(executable(**arrays), expected):
                    np.testing.assert_array_equal(actual, reference)
                    if actual.dtype.kind == 'f':
                        np.testing.assert_array_equal(np.signbit(actual[reference == 0]), np.signbit(reference[reference == 0]))
                    elif actual.dtype == np.bool_:
                        np.testing.assert_array_equal(actual.view(np.uint8), reference.astype(np.uint8))
                for name, value in arrays.items(): np.testing.assert_array_equal(value, originals[name])
                executables.append(executable)
        return executables

    def test_reshape_types_layouts_and_crossings(self):
        for dtype, numpy_type in (('f32', np.float32), ('i8', np.int8), ('u8', np.uint8), ('i32', np.int32), ('bool', np.bool_)):
            x = input_tensor('x', (3, 17), dtype)
            y = x.T.reshape(51)
            z = x.reshape(1, 3, 1, 17)
            kernel = Kernel('crossings', (y, z, y.reshape(3, 17).T))
            values = (np.arange(102).reshape(3, 34) * 31 - 137).astype(numpy_type)[:, ::-2]
            if dtype == 'bool': values = np.resize(np.array([0, 2, 255], np.uint8), (3, 34))[:, ::-2].view(np.bool_)
            self.check(kernel, {'x': values})
        x = input_tensor('x', (3, 17), 'f64')
        self.check(Kernel('double', x.T.reshape(51)), {'x': np.arange(51, dtype=np.float64).reshape(3, 17)}, engines=('scalar',))

    def test_all_axes_reductions_and_materialized_transpose(self):
        x = input_tensor('x', (2, 3, 17))
        values = np.random.default_rng(781).normal(size=(2, 3, 17)).astype(np.float32)[:, ::-1, ::-1]
        outputs = []
        for axis in range(3):
            for keep in (False, True):
                outputs += [x.sum(axis, keep), x.max(axis, keep), x.min(axis, keep)]
        reduced = x.sum(1)
        outputs += [reduced.T, reduced.reshape(34), reduced.sum(1)]
        self.check(Kernel('all_axes', outputs), {'x': values})

    def test_computed_transpose_without_reduction_or_extra_outputs(self):
        x = input_tensor('x', (3, 19))
        values = np.arange(114, dtype='f4').reshape(3, 38)[:, ::-2]
        self.check(Kernel('computed_transpose', (x + 1).T), {'x': values})
        self.check(Kernel('nested_computed_transpose', ((x * 2).T + 1).T), {'x': values})

    def test_broadcast_symbolic_scalar_and_empty(self):
        x = input_tensor('x', ('M', 'N'))
        kernel = Kernel('symbolic', x.expand_dims(0).broadcast_to(2, 'M', 'N'))
        self.check(kernel, {'x': np.arange(51, dtype=np.float32).reshape(3, 17)[:, ::-1]})
        for shape in ((), (1,), (1, 1)):
            x = input_tensor('x', shape)
            self.check(Kernel('scalar_expand', x.squeeze().broadcast_to(2, 3, 17)), {'x': np.full(shape, -0., np.float32)})
        for shape, output in (((0, 3, 17), (0, 51)), ((2, 0, 17), (0,)), ((2, 3, 0), (6, 0))):
            x = input_tensor('x', shape)
            kernel = Kernel('empty', (x.reshape(output), x.sum(len(shape)-1)))
            self.check(kernel, {'x': np.empty(shape, np.float32)})

    def test_higher_rank_scatter_and_computed_gather(self):
        base, i = input_tensor('base', (17,)), input_tensor('i', (2, 3, 19), 'i32')
        v = input_tensor('v', (3, 1))
        updated = base.scatter(i, v, reduction='add')
        lookup = (updated.reshape(1, 17) + 1).reshape(17).gather(i, other=-7.)
        self.check(Kernel('higher_scatter', (updated, lookup, lookup.sum(2))),
                   {'base': np.zeros(17, np.float32), 'i': np.arange(114, dtype=np.int32).reshape(2, 3, 19) % 23 - 2,
                    'v': np.array([[1], [2], [3]], np.float32)})

    def test_block_quantization(self):
        values = np.random.default_rng(43).normal(size=(8, 15)).astype(np.float32)
        values[:4, :5] = 0
        kernel = block_quantization(input_tensor('x', (8, 15)))
        for vectors in (1, 4): self.check(kernel, {'x': values[:, ::-1]}, vectors=vectors)

    def test_protected_cross_row_tail(self):
        x = input_tensor('x', (3, 17))
        kernel = Kernel('protected_shape', x.T.reshape(51))
        arrays = {'x': np.arange(51, dtype=np.float32).reshape(3, 17)}
        for executable in self.check(kernel, arrays):
            pid = os.fork()
            if pid == 0:
                try:
                    page = mmap.PAGESIZE
                    region = mmap.mmap(-1, 2 * page)
                    raw = np.frombuffer(region, np.uint8)
                    protected = np.ndarray((3, 17), np.float32, buffer=region, offset=page-204)
                    protected[:] = arrays['x']
                    libc = ctypes.CDLL(None, use_errno=True)
                    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                    if libc.mprotect(raw.ctypes.data + page, page, 0): os._exit(2)
                    np.testing.assert_array_equal(executable(x=protected)[0], arrays['x'].T.reshape(51))
                    os._exit(0)
                except BaseException:
                    import traceback
                    traceback.print_exc()
                    os._exit(3)
            _, status = os.waitpid(pid, 0)
            self.assertEqual(status, 0, f'protected shape child failed: {status}')

    def test_shape_workspace_reuse_and_aliases(self):
        x = input_tensor('x', (2, 3, 17))
        kernel = Kernel('shape_reuse', (x.sum(1).T, x.reshape(6, 17)))
        arrays = {'x': np.arange(102, dtype=np.float32).reshape(2, 3, 17)}
        for executable in self.check(kernel, arrays):
            size = executable.workspace_bytes
            raw = np.full(size + 128, 0xA5, np.uint8)
            workspace = raw[64:64 + size]
            for shift in (1., -2.):
                values = arrays['x'] + np.float32(shift)
                for actual, expected in zip(executable(x=values, workspace=workspace), kernel.interpret(x=values)):
                    np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(raw[:64], 0xA5)
                np.testing.assert_array_equal(raw[64 + size:], 0xA5)
            outputs = (np.empty((17, 2), np.float32), arrays['x'].reshape(6, 17))
            with self.assertRaises(ValueError): executable(**arrays, outputs=outputs, workspace=workspace)

    def test_computed_gather_mask_guards_source(self):
        x, i = input_tensor('x', (3, 17)), input_tensor('i', (19,), 'i32')
        mask = input_tensor('mask', (19,), 'bool')
        kernel = Kernel('guarded_computed', (x.T + 1).reshape(51).gather(i, mask=mask, other=-7.))
        arrays = {'x': np.arange(51, dtype=np.float32).reshape(3, 17),
                  'i': np.arange(19, dtype=np.int32), 'mask': np.zeros(19, bool)}
        for executable in self.check(kernel, arrays):
            self.assertEqual(executable.workspace_bytes, 0)
            pid = os.fork()
            if pid == 0:
                try:
                    page = mmap.PAGESIZE
                    region = mmap.mmap(-1, page)
                    protected = np.ndarray((3, 17), np.float32, buffer=region)
                    libc = ctypes.CDLL(None, use_errno=True)
                    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                    if libc.mprotect(protected.ctypes.data, page, 0): os._exit(2)
                    for indices, selected in ((arrays['i'], arrays['mask']),
                                               (np.full(19, 2147483647, np.int32), ~arrays['mask'])):
                        np.testing.assert_array_equal(executable(x=protected, i=indices, mask=selected)[0], -7.)
                    os._exit(0)
                except BaseException:
                    import traceback
                    traceback.print_exc()
                    os._exit(3)
            _, status = os.waitpid(pid, 0)
            self.assertEqual(status, 0, f'computed gather accessed protected source: {status}')


if __name__ == '__main__': unittest.main()
