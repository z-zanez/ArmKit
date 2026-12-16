import ctypes
import mmap
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, gather, input_tensor, select
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import Lowerer


class GatherTests(unittest.TestCase):
    def test_reference_broadcast_scalar_empty_and_bounds(self):
        for length in (0, 7):
            for shape in ((), (0,), (17,), (3, 17)):
                x = input_tensor('x', (length,))
                i = input_tensor('i', shape, 'i32')
                m = input_tensor('m', (), 'bool')
                values = np.arange(length, dtype=np.float32) + 3
                indices = np.resize(np.array([-2147483648, -1, 0, 6, 7, 2147483647], np.int32), shape)
                kernel = Kernel('reference', gather(x, i, mask=m, other=-3.))
                for enabled in (False, True):
                    actual = kernel.interpret(x=values, i=indices, m=np.array(enabled))[0]
                    expected = np.full(shape, -3., np.float32)
                    for pos in np.ndindex(shape):
                        if enabled and 0 <= indices[pos] < length:
                            expected[pos] = values[indices[pos]]
                    np.testing.assert_array_equal(actual, expected)
                self.assertEqual(kernel.digest, Kernel.from_json(kernel.to_json()).digest)

    def test_legality_and_symbolic_shapes(self):
        x = input_tensor('x', ('N',))
        i = input_tensor('i', ('M',), 'i32')
        kernel = Kernel('symbolic', x.gather(i))
        self.assertEqual(kernel.specialize({'N': 7, 'M': 13}).outputs[0].shape, (13,))
        with self.assertRaises(ValueError): gather(input_tensor('a', (2, 2)), i)
        with self.assertRaises(TypeError): gather(x, i.cast('f32'))
        with self.assertRaises(TypeError): gather(x, i, mask=i)
        with self.assertRaises(TypeError): gather(x, i, other=i)
        with self.assertRaises(TypeError): i & True
        self.assertEqual((~i).op, 'bit_not')
        self.assertEqual((~i).type, i.type)
        with self.assertRaises(TypeError): (i > 0) | i

    def test_independent_code_generation(self):
        x, i = input_tensor('x', (71,)), input_tensor('i', (17,), 'i32')
        m = input_tensor('m', (17,), 'bool')
        mask = (~m | (i > 3)) ^ (i < 7)
        kernel = Kernel('gather', (x.gather(i, mask=mask, other=-3.), mask))
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 32, 1)), target)
        c, llvm = VectorCEmitter().emit(program), VectorLLVMEmitter().emit(program)
        self.assertIn('svld1_gather_s32index_f32', c)
        self.assertIn('llvm.masked.gather.nxv4f32.nxv4p0', llvm)
        self.assertNotIn('getelementptr inbounds', llvm)
        scalar = Lowerer(kernel, Schedule()).lower()
        self.assertIn('if (', CEmitter().emit(scalar))
        self.assertIn('phi float', LLVMEmitter().emit(scalar))
        for text in (c, llvm): self.assertNotIn('cblas', text)
        computed = lower_sve(Kernel('computed', (x + 1).gather(i)),
                             Schedule(matrix_engine='sve', tile=(1, 32, 1)), target)
        self.assertIn('svptest_any', VectorCEmitter().emit(computed))
        self.assertIn('phi float', VectorLLVMEmitter().emit(computed))

    def test_reference_boolean_composition(self):
        a, b = input_tensor('a', (5,), 'bool'), input_tensor('b', (), 'bool')
        kernel = Kernel('logic', (a & b, a | b, a ^ b, ~a, True & a, False | a, True ^ a))
        array = np.array([False, True, False, True, True])
        expected = (array, np.ones(5, bool), ~array, ~array, array, array, ~array)
        for actual, reference in zip(kernel.interpret(a=array, b=np.array(True)), expected):
            np.testing.assert_array_equal(actual, reference)

    def test_large_logical_source(self):
        length = 2**31 + 3
        x, i = input_tensor('x', (length,)), input_tensor('i', (5,), 'i32')
        kernel = Kernel('large_source', x.gather(i, other=-7.))
        indices = np.array([-2147483648, -1, 0, 1, 2147483647], np.int32)
        source = np.broadcast_to(np.array([19.], np.float32), (length,))
        np.testing.assert_array_equal(kernel.interpret(x=source, i=indices)[0], [-7, -7, 19, 19, 19])
        program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 32, 1)),
                            Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))
        self.assertLess(program.workspace_bytes, 1024)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated SVE machine')
class NativeGatherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get('AKS_TEST_ARTIFACTS')
        cls.compiler = Compiler(cache_dir=str(Path(retained) / 'gather') if retained else cls.temporary.name)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temporary.cleanup()

    def check(self, kernel, arrays, engines=('scalar', 'sve')):
        expected = kernel.interpret(**arrays)
        executables = []
        for engine in engines:
            schedule = Schedule() if engine == 'scalar' else Schedule(matrix_engine='sve', tile=(2, 3 * self.target.sve_bits // 32, 1))
            for backend in ('c', 'llvm'):
                executable = self.compiler.build(kernel.bind(arrays), backend=backend, schedule=schedule)
                for actual, reference in zip(executable(**arrays), expected):
                    np.testing.assert_array_equal(actual, reference)
                    if actual.dtype == np.bool_:
                        np.testing.assert_array_equal(actual.view(np.uint8), reference.astype(np.uint8))
                executables.append(executable)
        return executables

    def test_dtypes_strides_broadcast_and_extremes(self):
        for dtype, np_type in (('f32', np.float32), ('i8', np.int8), ('u8', np.uint8), ('i32', np.int32), ('bool', np.bool_)):
            source = (np.arange(142) * 70001 - 317).astype(np_type)
            if dtype == 'bool': source = (np.arange(142) % 3 == 0)
            indices = np.resize(np.array([-2147483648, -1, 0, 1, 70, 71, 2147483647, 8], np.int32), (3, 67))[:, ::-1]
            mask = (np.arange(67) % 3 == 0)[::-1]
            x, i = input_tensor('x', (71,), dtype), input_tensor('i', indices.shape, 'i32')
            m, o = input_tensor('m', (67,), 'bool'), input_tensor('o', (3, 1), dtype)
            fallback = np.array([0, 1, 0] if dtype == 'bool' else [3, 7, 11], dtype=np_type)[:, None]
            result = x.gather(i, mask=~m & (i < 75), other=o)
            kernel = Kernel('typed_gather', (result, select(m, ~m, m | True)))
            for values in (source[:71], source[::2], source[::-2], np.broadcast_to(source[:1], (71,))):
                self.check(kernel, {'x': values, 'i': indices, 'm': mask, 'o': fallback})

    def test_empty_scalar_and_broadcast_indices(self):
        for length, shape in ((0, (17,)), (1, (0,)), (1, ()), (7, (0, 13)), (7, (3, 0))):
            x, i = input_tensor('x', (length,)), input_tensor('i', shape, 'i32')
            self.check(Kernel('edge', x.gather(i)), {'x': np.arange(length, dtype=np.float32), 'i': np.zeros(shape, np.int32)})
        x, i = input_tensor('x', (7,)), input_tensor('i', (), 'i32')
        other = input_tensor('other', (3, 17))
        self.check(Kernel('broadcast', x.gather(i, other=other)),
                   {'x': np.arange(7, dtype=np.float32), 'i': np.array(3, np.int32), 'other': np.ones((3, 17), np.float32)})
        for dtype in ('f32', 'bool'):
            x = input_tensor('x', (1,), dtype)
            kernel = Kernel('one', x.gather(i, other=0))
            self.check(kernel, {'x': np.ones(1, np.float32 if dtype == 'f32' else np.bool_)[::-1], 'i': np.array(0, np.int32)})

    def test_nested_gather_reduction_and_cast(self):
        x = input_tensor('x', (71,))
        index_source = input_tensor('indices', (23,), 'i32')
        i = input_tensor('i', (3, 17), 'i32')
        selected = index_source.gather(i, other=-1)
        values = x.gather(selected, other=0.)
        kernel = Kernel('nested', (values.sum(1), values.sum(0), values.cast('i8', rounding='nearest_even', saturate=True)))
        arrays = {'x': np.arange(71, dtype=np.float32), 'indices': np.arange(23, dtype=np.int32) * 2,
                  'i': np.arange(51, dtype=np.int32).reshape(3, 17) % 25 - 1}
        self.check(kernel, arrays)
        self.check(Kernel('computed', (x + 1).gather(i).sum(1)),
                   {'x': arrays['x'], 'i': arrays['i']})
        rows = input_tensor('rows', (71, 3))
        self.check(Kernel('computed_reduction', rows.sum(1).gather(i)),
                   {'rows': np.arange(213, dtype=np.float32).reshape(71, 3), 'i': arrays['i']})

    def test_large_logical_source(self):
        length = 2**31 + 3
        x, i = input_tensor('x', (length,)), input_tensor('i', (17,), 'i32')
        indices = np.resize(np.array([-2147483648, -1, 0, 1, 2147483647], np.int32), 17)
        self.check(Kernel('large_source', x.gather(i, other=-7.)),
                   {'x': np.broadcast_to(np.array([19.], np.float32), (length,)), 'i': indices})

    def test_boolean_noncanonical_storage_and_inplace(self):
        raw = np.resize(np.array([0, 2, 128, 255, 1], np.uint8), (3, 67))
        x = input_tensor('x', raw.shape, 'bool')
        for array in (raw.view(np.bool_), raw[:, ::-1].view(np.bool_)):
            self.check(Kernel('booleans', (x, ~x, x & True, x | False, x ^ True)), {'x': array})
        source = input_tensor('source', (67,), 'bool')
        index = input_tensor('index', (71,), 'i32')
        for array in (raw[0].view(np.bool_), raw[0, ::-1].view(np.bool_)):
            self.check(Kernel('bool_gather', source.gather(index, other=True)),
                       {'source': array, 'index': np.arange(71, dtype=np.int32) - 2})
        for executable in self.check(Kernel('bool_inplace', ~x), {'x': raw.view(np.bool_)}):
            array = raw.copy().view(np.bool_)
            expected = ~array
            executable(x=array, outputs=(array,))
            np.testing.assert_array_equal(array.view(np.uint8), expected.astype(np.uint8))

    def test_guards_and_alias_rejection(self):
        x, i = input_tensor('x', (71,)), input_tensor('i', (71,), 'i32')
        values, indices = np.arange(71, dtype=np.float32), np.arange(70, -1, -1, dtype=np.int32)
        for executable in self.check(Kernel('guards', x.gather(i)), {'x': values, 'i': indices}):
            with self.assertRaisesRegex(ValueError, 'overlap'):
                executable(x=values, i=indices, outputs=(values,))
            backing = np.full(135, -919., np.float32)
            workspace = np.full(executable.workspace_bytes + 128, 0xA5, np.uint8)
            executable(x=values, i=indices, outputs=(backing[32:-32],), workspace=workspace[64:-64])
            np.testing.assert_array_equal(backing[32:-32], values[::-1])
            np.testing.assert_array_equal(backing[:32], -919.)
            np.testing.assert_array_equal(backing[-32:], -919.)
            np.testing.assert_array_equal(workspace[:64], 0xA5)
            np.testing.assert_array_equal(workspace[-64:], 0xA5)

    def test_protected_page_masked_reads(self):
        page = mmap.PAGESIZE
        length = page // 4 * 2
        x, i = input_tensor('x', (length,)), input_tensor('i', (17,), 'i32')
        m = input_tensor('m', (17,), 'bool')
        indices = np.resize(np.array([0, page // 4, -1, length, 2147483647, -2147483648], np.int32), 17)
        mask = indices != page // 4
        kernel = Kernel('protected', x.gather(i, mask=m, other=-7.))
        executables = self.check(kernel, {'x': np.ones(length, np.float32), 'i': indices, 'm': mask})
        for executable in executables:
            for step in (1, 2, -2):
                self.protected_child(executable, length, page, step, indices, mask)

    def protected_child(self, executable, length, page, step, indices, mask):
        pid = os.fork()
        if pid == 0:
            try:
                region = mmap.mmap(-1, page * 4)
                storage = np.ndarray((length * 2,), np.float32, buffer=region)
                storage[:] = 1.
                array = storage[:length] if step == 1 else storage[::step]
                libc = ctypes.CDLL(None, use_errno=True)
                libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                hidden = array.ctypes.data + (page // 4) * array.strides[0]
                if libc.mprotect(hidden // page * page, page, 0): os._exit(2)
                actual = executable(x=array, i=indices, m=mask)[0]
                np.testing.assert_array_equal(actual, np.where(indices == 0, 1., -7.))
                # No indexed loads may execute when every lane is masked off.
                if libc.mprotect(storage.ctypes.data, page * 4, 0): os._exit(3)
                actual = executable(x=array, i=indices, m=np.zeros(17, bool))[0]
                np.testing.assert_array_equal(actual, -7.)
                os._exit(0)
            except BaseException: os._exit(4)
        _, status = os.waitpid(pid, 0)
        self.assertEqual(status, 0, f'protected-page child failed: {status}')

    def test_gather_machine_code(self):
        x, i = input_tensor('x', (71,)), input_tensor('i', (67,), 'i32')
        for executable in self.check(Kernel('instructions', x.gather(i)),
                {'x': np.arange(71, dtype=np.float32), 'i': np.arange(67, dtype=np.int32)}, engines=('sve',)):
            objdump = Path(self.compiler.identity['compiler']).with_name('llvm-objdump')
            assembly = subprocess.run([str(objdump), '-d', str(executable.library)], check=True, capture_output=True, text=True).stdout
            self.assertRegex(assembly, r'ld1w\s+.*\[x\d+, z\d+\.')
            self.assertNotIn('smstart', assembly)


if __name__ == '__main__': unittest.main()
