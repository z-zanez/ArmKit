import ctypes
import json
import mmap
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, block_scaled_matmul
from aks.arm import lower_sve, lower_sme
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter, ArmCEmitter, ArmLLVMEmitter
from aks.lowering import lower
from aks.codegen import CEmitter, LLVMEmitter
from aks.transforms import common_subexpressions
from aks.types import SliceDim, BroadcastDim, TensorType


class IndexingTests(unittest.TestCase):
    def test_reference_indexing_and_layouts(self):
        values = np.arange(120, dtype=np.float32).reshape(4, 5, 6)[:, ::-1, ::-1]
        x = input_tensor('x', values.shape)
        keys = [(slice(None), slice(1, 4), slice(None, None, -2)),
                (None, -1, Ellipsis, None), (2, 3, -1), (), Ellipsis,
                (slice(3, 0, -1), 2, slice(4, None, -1)),
                (slice(500, None), Ellipsis), (None, Ellipsis, slice(-100, 100, 2)),
                (slice(None, None, 10**100), Ellipsis)]
        for key in keys:
            kernel = Kernel('indexed', x[key])
            actual = kernel.interpret(x=values)[0]
            np.testing.assert_array_equal(actual, values[key])
            self.assertFalse(np.shares_memory(actual, values))
            self.assertEqual(kernel.digest, Kernel.from_json(kernel.to_json()).digest)

    def test_random_slice_bounds_match_numpy(self):
        rng = np.random.default_rng(815)
        limits = [None, -100, -7, -1, 0, 1, 4, 17, 100]
        for _ in range(150):
            shape = tuple(int(n) for n in rng.integers(0, 7, size=3))
            key = tuple(slice(limits[int(rng.integers(len(limits)))], limits[int(rng.integers(len(limits)))],
                              int(rng.choice([-3, -2, -1, 1, 2, 4]))) for _ in shape)
            values = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
            x = input_tensor('x', shape, 'i32')
            actual = Kernel('random_slices', x[key]).interpret(x=values)[0]
            np.testing.assert_array_equal(actual, values[key])

    def test_symbolic_slice_dimensions(self):
        x = input_tensor('x', ('M', 'N'))
        part = x[1::2, -2::-3][:, ::-1]
        kernel = Kernel('symbolic', (part, part.expand_dims(0).broadcast_to(2, *part.shape)))
        self.assertIsInstance(part.shape[0], SliceDim)
        self.assertEqual(kernel.digest, Kernel.from_json(kernel.to_json()).digest)
        self.assertEqual(kernel.digest, common_subexpressions(kernel).digest)
        for shape in ((7, 19), (0, 0), (1, 1), (2, 2)):
            values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            actual = kernel.interpret(x=values)
            np.testing.assert_array_equal(actual[0], values[1::2, -2::-3][:, ::-1])
            self.assertEqual(actual[1].shape, (2,) + actual[0].shape)
        with self.assertRaises(IndexError): Kernel('bound', x[-2, :]).specialize({'M': 1, 'N': 7})
        with self.assertRaises(ValueError): input_tensor('bad', part.shape)

    def test_invalid_indices_and_serialized_dimensions(self):
        x = input_tensor('x', (3, 4))
        for key in ((Ellipsis, Ellipsis), (0, 1, 2), (3, 0), (-4, 0)):
            with self.assertRaises(IndexError): x[key]
        for key in (True, [1, 2], 1.2, slice(None, None, True), input_tensor('i', (2,), 'i32')):
            with self.assertRaises(TypeError): x[key]
        with self.assertRaises(ValueError): x[::0]
        with self.assertRaises(IndexError): input_tensor('empty', (0,))[0]
        for dim in ({'bad': 1}, {'slice_length': ['N', 0, None, 0]}, {'slice_length': ['N', 0, None]}):
            with self.assertRaises(ValueError): TensorType((dim,))
        kernel = Kernel('tamper', input_tensor('x', ('N',))[::2])
        record = kernel.to_dict()
        record['nodes'][-1]['type']['shape'][0]['slice_length'][-1] = 3
        with self.assertRaises(ValueError): Kernel.from_json(json.dumps(record))

    def test_symbolic_slice_composition_and_constraints(self):
        x = input_tensor('x', ('M', 'N'))
        center = x[1:-1, 1:-1]
        stencil = center * -4 + x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:]
        self.assertIsInstance(stencil.shape[0], BroadcastDim)
        kernel = Kernel('stencil', (stencil, center.broadcast_to(stencil.shape), stencil.reshape(stencil.shape)))
        self.assertEqual(kernel.digest, Kernel.from_json(kernel.to_json()).digest)
        self.assertEqual(kernel.digest, common_subexpressions(kernel).digest)
        for shape in ((7, 19), (3, 3), (2, 2), (0, 0), (1, 1)):
            values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            expected = values[1:-1, 1:-1] * -4 + values[:-2, 1:-1] + values[2:, 1:-1] + values[1:-1, :-2] + values[1:-1, 2:]
            actual = kernel.interpret(x=values)
            np.testing.assert_array_equal(actual[0], expected)
            np.testing.assert_array_equal(actual[1], values[1:-1, 1:-1])
            np.testing.assert_array_equal(actual[2], expected)
        with self.assertRaises(ValueError): input_tensor('bad', stencil.shape)
        with self.assertRaises(ValueError): input_tensor('a', ('M',)) + input_tensor('b', ('N',))
        mismatch = Kernel('mismatch', x[:-1] + x[2:])
        with self.assertRaises(ValueError): mismatch.specialize({'M': 7, 'N': 19})
        broadcast = Kernel('broadcast', x[:1].broadcast_to(x[:-2].shape))
        self.assertEqual(broadcast.specialize({'M': 7, 'N': 19}).outputs[0].shape, (5, 19))
        invalid = Kernel('invalid_broadcast', x[:-1].broadcast_to(x[2:].shape))
        with self.assertRaises(ValueError): invalid.specialize({'M': 7, 'N': 19})
        a, b = input_tensor('a', ('M', 'K')), input_tensor('b', ('K', 'N'))
        product = Kernel('derived_matmul', a[:, 1:-1] @ b[:-2])
        self.assertEqual(product.digest, Kernel.from_json(product.to_json()).digest)
        product.specialize({'M': 3, 'K': 7, 'N': 4})
        bad_product = Kernel('bad_matmul', a[:, 1:] @ b[:-2])
        with self.assertRaises(ValueError): bad_product.specialize({'M': 3, 'K': 7, 'N': 4})
        # Matching length one must not allow broadcast in a matrix contraction.
        with self.assertRaises(ValueError): bad_product.specialize({'M': 3, 'K': 3, 'N': 4})
        for dim in ({'broadcast': ['M', 'N']}, {'broadcast': [1]}, {'broadcast': ['M', {'bad': 3}]}):
            with self.assertRaises(ValueError): TensorType((dim,))

    def test_scalar_and_empty_ownership(self):
        x = input_tensor('x', ())
        for key in ((), Ellipsis, None, (None, Ellipsis, None)):
            np.testing.assert_array_equal(Kernel('scalar', x[key]).interpret(x=np.array(-0., np.float32))[0], np.array(-0., np.float32)[key])
        x = input_tensor('x', (0, 3))
        self.assertEqual(x[::-1, None, ::-1].shape, (0, 1, 3))

    def test_independent_emitters_and_slice_only_packing(self):
        x = input_tensor('x', (128, 256))
        kernel = Kernel('small_slice', x[1:4, 3:9:2])
        program = lower(kernel)
        self.assertIn('aks_kernel', CEmitter().emit(program))
        self.assertIn('define i32 @aks_kernel', LLVMEmitter().emit(program))
        target = Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', 'sme-f32f32'), sve_bits=512, sme_bits=512)
        program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 32, 1)), target)
        self.assertEqual(program.workspace_bytes, 64)
        for text in (VectorCEmitter().emit(program), VectorLLVMEmitter().emit(program)):
            self.assertNotIn('cblas', text)
        a, b = input_tensor('a', (18, 10)), input_tensor('b', (10, 34))
        program = lower_sme(Kernel('submatrix', a[1:17, 1:9] @ b[1:9, 1:33]),
                            Schedule(matrix_engine='sme', tile=(16, 32, 32)), target)
        self.assertIn('svmopa', ArmCEmitter().emit(program))
        self.assertIn('llvm.aarch64.sme', ArmLLVMEmitter().emit(program))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated Arm machine')
class NativeIndexingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get('AKS_TEST_ARTIFACTS')
        cls.compiler = Compiler(cache_dir=str(Path(retained) / 'indexing') if retained else cls.temporary.name)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temporary.cleanup()

    def check(self, kernel, arrays, engines=('scalar', 'sve'), pairing=False):
        expected = kernel.interpret(**arrays)
        executables = []
        for engine in engines:
            schedule = Schedule() if engine == 'scalar' else Schedule(matrix_engine=engine,
                tile=(16, 32, 32) if engine == 'sme' else (2, self.target.sve_bits // 16, 1), pair_scale_groups=pairing)
            for backend in ('c', 'llvm'):
                executable = self.compiler.build(kernel.bind(arrays), schedule=schedule, backend=backend)
                for actual, reference in zip(executable(**arrays), expected):
                    if any(node.op == 'matmul' and node.dtype.floating for node in kernel.nodes):
                        np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-5)
                    else: np.testing.assert_array_equal(actual, reference)
                    if actual.dtype.kind == 'f':
                        np.testing.assert_array_equal(np.signbit(actual[reference == 0]), np.signbit(reference[reference == 0]))
                    elif actual.dtype == np.bool_:
                        np.testing.assert_array_equal(actual.view(np.uint8), reference.astype(np.uint8))
                executables.append(executable)
        return executables

    def test_typed_slices_and_computed_expressions(self):
        for dtype, ty in (('f32', np.float32), ('i8', np.int8), ('u8', np.uint8), ('i32', np.int32), ('bool', np.bool_)):
            values = (np.arange(3*5*38).reshape(3, 5, 38) * 17).astype(ty)[:, ::-1, ::-2]
            if dtype == 'bool': values = np.resize(np.array([0, 2, 255], np.uint8), (3, 5, 38))[:, ::-1, ::-2].view(np.bool_)
            x = input_tensor('x', values.shape, dtype)
            computed = ~x if dtype == 'bool' else x + 1
            outputs = (x[None, 1, ::-2, 1:-2:2].T, computed[::-1, -1, ::-2], x[..., -1], x[1, 2, 3],
                       x[::10**100, ..., ::-10**100])
            self.check(Kernel('typed_slices', outputs), {'x': values})
        x = input_tensor('x', (3, 19), 'f64')
        self.check(Kernel('double_slice', x[::-1, ::2]), {'x': np.arange(57, dtype=np.float64).reshape(3, 19)}, engines=('scalar',))

    def test_symbolic_empty_scalar_and_reductions(self):
        x = input_tensor('x', ('M', 'N'))
        part = x[1::2, ::-2]
        kernel = Kernel('symbolic_slices', (part, part.sum(1), part.sum(0)[::-1], part.max(1, True)))
        for shape in ((7, 19), (0, 19), (7, 0), (1, 1)):
            self.check(kernel, {'x': np.arange(np.prod(shape), dtype=np.float32).reshape(shape)})
        x = input_tensor('x', ())
        self.check(Kernel('scalar_slice', (x[()], x[None, Ellipsis, None])), {'x': np.array(-0., np.float32)})

    def test_fp32_submatrix_and_inserted_axes(self):
        rng = np.random.default_rng(328)
        for m, n, k in ((16, 32, 8), (19, 35, 7)):
            a, b = input_tensor('a', (m+2, k+2)), input_tensor('b', (n+2, k+2))
            bias = input_tensor('bias', (n+2,))
            result = a[1:-1, 1:-1] @ b[1:-1, 1:-1].T + bias[1:-1]
            arrays = {'a': rng.normal(size=a.shape).astype(np.float32)[::-1],
                      'b': rng.normal(size=b.shape).astype(np.float32), 'bias': rng.normal(size=bias.shape).astype(np.float32)}
            self.check(Kernel('fp32_submatrix', result), arrays, engines=('scalar', 'sve', 'sme'))
        a, b = input_tensor('a', (19,)), input_tensor('b', (35,))
        self.check(Kernel('outer', a[:, None] @ b[None, :]),
                   {'a': np.arange(19, dtype=np.float32), 'b': np.arange(35, dtype=np.float32)}, engines=('scalar', 'sve', 'sme'))

    def test_int8_submatrix_and_block_scales(self):
        for m, n, k in ((16, 32, 8), (19, 35, 7)):
            a, b = input_tensor('a', (m+2, k+2), 'i8'), input_tensor('b', (k+2, n+2), 'i8')
            arrays = {'a': (np.arange(np.prod(a.shape)).reshape(a.shape) % 9 - 4).astype(np.int8),
                      'b': (np.arange(np.prod(b.shape)).reshape(b.shape) % 7 - 3).astype(np.int8)}
            av, bv = a[1:-1, 1:-1], b[1:-1, 1:-1]
            self.check(Kernel('int8_slice', av @ bv), arrays, engines=('scalar', 'sme'))
        sa, sb = input_tensor('sa', (7, 5)), input_tensor('sb', (5, 9))
        scaled = block_scaled_matmul(av, bv, sa[1:-1, 1:-1], sb[1:-1, 1:-1], block=(4, 5, 3))
        arrays.update(sa=np.full(sa.shape, .125, np.float32), sb=np.full(sb.shape, .25, np.float32))
        self.check(Kernel('scaled_slices', scaled), arrays, engines=('scalar', 'sme'))
        self.check(Kernel('paired_slices', scaled), arrays, engines=('sme',), pairing=True)

    def test_symbolic_stencil_composition(self):
        rng = np.random.default_rng(893)
        x = input_tensor('x', ('M', 'N'))
        result = x[1:-1, 1:-1] * -4 + x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:]
        for shape in ((7, 39), (3, 3), (2, 19), (7, 0)):
            self.check(Kernel('five_point', result), {'x': rng.normal(size=shape).astype(np.float32)[:, ::-1]})

    def test_high_rank_matrix_views(self):
        rng = np.random.default_rng(710)
        a, b = input_tensor('a', (2, 'M', 'K')), input_tensor('b', (3, 'N', 'K'))
        bias = input_tensor('bias', (2, 3, 'N'))
        product = a[1, :, 1:-1] @ b[-1, :, :-2].T + bias[0, 1]
        arrays = {'a': rng.normal(size=(2, 19, 9)).astype(np.float32)[::-1, ::-1],
                  'b': rng.normal(size=(3, 35, 9)).astype(np.float32)[:, :, ::-1],
                  'bias': rng.normal(size=(2, 3, 35)).astype(np.float32)[:, :, ::-1]}
        self.check(Kernel('batch_selection', product), arrays, engines=('scalar', 'sve', 'sme'))
        a, b = input_tensor('a', (2, 19, 9), 'i8'), input_tensor('b', (3, 9, 35), 'i8')
        self.check(Kernel('batch_int8', a[-1, :, 1:-1] @ b[1, :-2, :]),
                   {'a': rng.integers(-4, 5, a.shape, dtype=np.int8)[:, ::-1],
                    'b': rng.integers(-3, 4, b.shape, dtype=np.int8)[:, :, ::-1]}, engines=('scalar', 'sme'))

    def test_protected_unselected_rows_and_tail(self):
        page = mmap.PAGESIZE
        shape = (6, page // 4)
        x = input_tensor('x', shape)
        kernel = Kernel('protected_slice', x[::2, -17::2])
        values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        reference = values[::2, -17::2].copy()
        for executable in self.check(kernel, {'x': values}):
            pid = os.fork()
            if pid == 0:
                try:
                    region = mmap.mmap(-1, 6 * page)
                    array = np.ndarray(shape, np.float32, buffer=region)
                    array[:] = values
                    libc = ctypes.CDLL(None, use_errno=True)
                    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                    for row in (1, 3, 5):
                        if libc.mprotect(array.ctypes.data + row * page, page, 0): os._exit(2)
                    np.testing.assert_array_equal(executable(x=array)[0], reference)
                    os._exit(0)
                except BaseException:
                    import traceback
                    traceback.print_exc()
                    os._exit(3)
            _, status = os.waitpid(pid, 0)
            self.assertEqual(status, 0, f'unselected slice data accessed: {status}')

    def test_mutation_workspace_and_aliases(self):
        x = input_tensor('x', (7, 39))
        kernel = Kernel('reuse_slice', x[1::2, ::-2])
        arrays = {'x': np.arange(273, dtype=np.float32).reshape(7, 39)}
        for executable in self.check(kernel, arrays):
            size = executable.workspace_bytes
            raw = np.full(size+128, 0xA5, np.uint8)
            workspace = raw[64:64+size]
            for shift in (1., 2.):
                values = arrays['x'] + np.float32(shift)
                np.testing.assert_array_equal(executable(x=values, workspace=workspace)[0], values[1::2, ::-2])
                np.testing.assert_array_equal(raw[:64], 0xA5)
                np.testing.assert_array_equal(raw[64+size:], 0xA5)
            alias = arrays['x'].ravel()[:60].reshape(3, 20)
            with self.assertRaises(ValueError): executable(**arrays, outputs=(alias,), workspace=workspace)


if __name__ == '__main__': unittest.main()
