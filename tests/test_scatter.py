import ctypes
import json
import mmap
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, scatter
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower


class ScatterTests(unittest.TestCase):
    def test_reference_order_mask_bounds_and_no_mutation(self):
        b, i = input_tensor('b', (5,)), input_tensor('i', (7,), 'i32')
        v, m = input_tensor('v', (7,)), input_tensor('m', (7,), 'bool')
        outputs = tuple(scatter(b, i, v, mask=m, reduction=mode) for mode in ('replace', 'add', 'max', 'min'))
        kernel = Kernel('reference', outputs)
        arrays = {'b': np.array([3, 4, 5, 6, 7], np.float32),
                  'i': np.array([0, 1, 0, -1, 2147483647, 0, 1], np.int32),
                  'v': np.array([9, 10, 11, 12, 13, 14, 15], np.float32),
                  'm': np.array([1, 1, 1, 1, 1, 0, 1], bool)}
        results = kernel.interpret(**arrays)
        for actual, expected in zip(results, ([11, 15, 5, 6, 7], [23, 29, 5, 6, 7], [11, 15, 5, 6, 7], [3, 4, 5, 6, 7])):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(arrays['b'], [3, 4, 5, 6, 7])
        self.assertEqual(Kernel.from_json(kernel.to_json()).digest, kernel.digest)

    def test_type_legality_and_symbolic_shapes(self):
        b, i = input_tensor('b', ('N',), 'i8'), input_tensor('i', ('M',), 'i32')
        node = b.scatter(i, 3, reduction='add')
        self.assertEqual(node.dtype.value, 'i8')
        self.assertEqual(Kernel('symbolic', node).specialize({'M': 7, 'N': 11}).outputs[0].shape, (11,))
        with self.assertRaises(ValueError): scatter(input_tensor('x', (3, 4)), i, 1)
        with self.assertRaises(TypeError): scatter(b, i.cast('f32'), 1)
        with self.assertRaises(TypeError): scatter(b, i, i)
        with self.assertRaises(TypeError): scatter(b, i, 1, mask=i)
        with self.assertRaises(ValueError): scatter(b, i, 1, reduction='atomic')
        with self.assertRaises(TypeError): scatter(input_tensor('p', (7,), 'bool'), i, True, reduction='add')
        concrete = Kernel('mode', node).specialize({'M': 7, 'N': 11})
        with self.assertRaises(NotImplementedError): lower(concrete, Schedule(math_mode='fast'))
        data = concrete.to_dict()
        data['nodes'][-1]['attrs']['reduction'] = 'unordered'
        with self.assertRaises(ValueError): Kernel.from_json(json.dumps(data))

    def test_order_wraparound_empty_and_broadcast(self):
        b, i = input_tensor('b', (1,)), input_tensor('i', (4,), 'i32')
        v = input_tensor('v', (4,))
        kernel = Kernel('ordered', b.scatter(i, v, reduction='add'))
        actual = kernel.interpret(b=np.zeros(1, np.float32), i=np.zeros(4, np.int32),
                                  v=np.array([1e20, 1, -1e20, 2], np.float32))[0]
        np.testing.assert_array_equal(actual, [2])
        b, i = input_tensor('b', (1,), 'i8'), input_tensor('i', (3,), 'i32')
        actual = Kernel('wrap', b.scatter(i, 127, reduction='add')).interpret(b=np.array([127], np.int8), i=np.zeros(3, np.int32))[0]
        np.testing.assert_array_equal(actual, [-4])
        b, i, v = input_tensor('b', (7,)), input_tensor('i', (3, 1), 'i32'), input_tensor('v', (1, 2))
        actual = Kernel('broadcast', b.scatter(i, v)).interpret(b=np.zeros(7, np.float32), i=np.array([[0], [1], [0]], np.int32), v=np.array([[5, 9]], np.float32))[0]
        np.testing.assert_array_equal(actual, [9, 9, 0, 0, 0, 0, 0])

    def test_independent_emitters_and_linear_materialization(self):
        b, i, v = input_tensor('b', (71,)), input_tensor('i', (3, 67), 'i32'), input_tensor('v', (3, 67))
        result = b.scatter(i, v, reduction='add')
        kernel = Kernel('materialized', (result, result + 1, result.sum(0)))
        scalar = lower(kernel)
        self.assertEqual(scalar.workspace_bytes, 320)
        self.assertIn('__builtin_memcpy', CEmitter().emit(scalar))
        self.assertIn('store float', LLVMEmitter().emit(scalar))
        program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 32, 1)),
                            Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))
        c, ir = VectorCEmitter().emit(program), VectorLLVMEmitter().emit(program)
        self.assertIn('svst1_scatter_s32index_f32', c)
        self.assertIn('llvm.masked.scatter.nxv4f32.nxv4p0', ir)
        self.assertIn('llvm.aarch64.sve.lastb', ir)
        for text in (c, ir): self.assertNotIn('cblas', text)

    def test_empty_consumer_does_not_materialize(self):
        b, i, v = input_tensor('b', (71,)), input_tensor('i', (67,), 'i32'), input_tensor('v', (67,))
        empty = input_tensor('empty', (0,), 'i32')
        kernel = Kernel('empty_consumer', b.scatter(i, v).gather(empty))
        programs = [lower(kernel), lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 32, 1)),
                     Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))]
        for program in programs:
            self.assertEqual(program.workspace_bytes, 0)
            self.assertEqual(program.body, [])
            self.assertEqual(program.setup, [])


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated SVE machine')
class NativeScatterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get('AKS_TEST_ARTIFACTS')
        cls.compiler = Compiler(cache_dir=str(Path(retained) / 'scatter') if retained else cls.temporary.name)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temporary.cleanup()

    def check(self, kernel, arrays, engines=('scalar', 'sve'), vectors=2):
        with np.errstate(invalid='ignore', over='ignore'):
            expected = kernel.interpret(**arrays)
        originals = {name: value.copy() for name, value in arrays.items()}
        executables = []
        for engine in engines:
            schedule = Schedule() if engine == 'scalar' else Schedule(matrix_engine='sve', tile=(2, self.target.sve_bits // 32 * vectors, 1))
            for backend in ('c', 'llvm'):
                executable = self.compiler.build(kernel.bind(arrays), schedule=schedule, backend=backend)
                actual = executable(**arrays)
                for value, reference in zip(actual, expected):
                    np.testing.assert_array_equal(value, reference)
                    if value.dtype.kind == 'f':
                        zeros = reference == 0
                        np.testing.assert_array_equal(np.signbit(value[zeros]), np.signbit(reference[zeros]))
                    elif value.dtype == np.bool_:
                        np.testing.assert_array_equal(value.view(np.uint8), reference.astype(np.uint8))
                for name, value in arrays.items(): np.testing.assert_array_equal(value, originals[name])
                executables.append(executable)
        return executables

    def test_all_modes_types_and_conflicts(self):
        for dtype, numpy_type in (('f32', np.float32), ('i8', np.int8), ('u8', np.uint8), ('i32', np.int32), ('bool', np.bool_)):
            base = (np.arange(142) * 101 - 37).astype(numpy_type)[::-2]
            values = (np.arange(201).reshape(3, 67) * 109 - 125).astype(numpy_type)[:, ::-1]
            if dtype == 'bool':
                base = np.resize(np.array([0, 2, 255, 0], np.uint8), 142)[::-2].view(np.bool_)
                values = np.resize(np.array([0, 128, 1], np.uint8), (3, 67))[:, ::-1].view(np.bool_)
            b, i = input_tensor('b', (71,), dtype), input_tensor('i', (3, 67), 'i32')
            v, m = input_tensor('v', (3, 67), dtype), input_tensor('m', (3, 67), 'bool')
            modes = ('replace',) if dtype == 'bool' else ('replace', 'add', 'max', 'min')
            kernel = Kernel('modes', tuple(b.scatter(i, v, mask=m, reduction=mode) for mode in modes))
            for indices in (np.arange(201, dtype=np.int32).reshape(3, 67) % 71,
                            np.arange(201, dtype=np.int32).reshape(3, 67) % 7,
                            np.zeros((3, 67), np.int32)):
                indices[0, :4] = [-2147483648, -1, 71, 2147483647]
                mask = (np.arange(201).reshape(3, 67) % 5 != 2)[:, ::-1]
                self.check(kernel, {'b': base, 'i': indices[:, ::-1], 'v': values, 'm': mask})

    def test_ordered_float_cancellation_across_vectors(self):
        b, i, v = input_tensor('b', (3,)), input_tensor('i', (3, 67), 'i32'), input_tensor('v', (3, 67))
        values = np.resize(np.array([1e20, 1., -1e20, 2.], np.float32), (3, 67))
        arrays = {'b': np.zeros(3, np.float32), 'i': np.zeros((3, 67), np.int32), 'v': values}
        kernel = Kernel('ordered', b.scatter(i, v, reduction='add'))
        for vectors in (1, 3, 4): self.check(kernel, arrays, vectors=vectors)

    def test_nonfinite_extrema_and_signed_zeros(self):
        b, i, v = input_tensor('b', (19,)), input_tensor('i', (37,), 'i32'), input_tensor('v', (37,))
        special = np.array([0., -0., np.inf, -np.inf, np.nan, 1., -1.], np.float32)
        kernel = Kernel('special', tuple(b.scatter(i, v, reduction=mode) for mode in ('add', 'max', 'min')))
        for indices in (np.arange(37, dtype=np.int32) % 19, np.arange(37, dtype=np.int32) % 7):
            self.check(kernel, {'b': np.resize(special, 19), 'i': indices, 'v': np.resize(special[::-1], 37)})

    def test_empty_scalar_broadcast_and_false_masks(self):
        for length, shape in ((0, (17,)), (7, (0,)), (7, (3, 0)), (1, ()), (7, (3, 17))):
            b, i = input_tensor('b', (length,)), input_tensor('i', shape, 'i32')
            result = b.scatter(i, 3., mask=False, reduction='add')
            self.check(Kernel('empty', (result, result.sum(0))),
                       {'b': np.arange(length, dtype=np.float32), 'i': np.zeros(shape, np.int32)})
        b, i, v = input_tensor('b', (7,)), input_tensor('i', (3, 1), 'i32'), input_tensor('v', (1, 17))
        self.check(Kernel('broadcast', b.scatter(i, v, reduction='add')),
                   {'b': np.zeros(7, np.float32), 'i': np.array([[0], [1], [0]], np.int32), 'v': np.arange(17, dtype=np.float32)[None, :]})

    def test_composed_materializations_and_gather(self):
        x, i, v = input_tensor('x', (7, 13)), input_tensor('i', (3, 17), 'i32'), input_tensor('v', (3, 17))
        first = x.sum(1).scatter(i, v, reduction='add')
        second = first.scatter(i, first.gather(i, other=0.) * v, reduction='max')
        kernel = Kernel('composed', (first, second, second.gather(i), second.sum(0), first + 1))
        arrays = {'x': np.arange(91, dtype=np.float32).reshape(7, 13)[:, ::-1],
                  'i': np.arange(51, dtype=np.int32).reshape(3, 17) % 9 - 1,
                  'v': np.arange(51, dtype=np.float32).reshape(3, 17)[:, ::-1]}
        self.check(kernel, arrays)
        # A reduction result is itself a materialized, rank-one gather source.
        self.check(Kernel('reduction_gather', x.sum(1).gather(i)), {'x': arrays['x'], 'i': arrays['i']})

    def test_scalar_double_workspace_alignment(self):
        b, i, v = input_tensor('b', (19,), 'f64'), input_tensor('i', (3, 17), 'i32'), input_tensor('v', (3, 17), 'f64')
        arrays = {'b': np.arange(19, dtype=np.float64)[::-1], 'i': np.arange(51, dtype=np.int32).reshape(3, 17) % 19,
                  'v': np.arange(51, dtype=np.float64).reshape(3, 17) / 7}
        kernel = Kernel('double', b.scatter(i, v, reduction='add'))
        for executable in self.check(kernel, arrays, engines=('scalar',)):
            scratch = np.zeros(executable.workspace_bytes + 8, np.uint8)[4:-4]
            np.testing.assert_array_equal(executable(**arrays, workspace=scratch)[0], kernel.interpret(**arrays)[0])

    def test_guards_mutation_and_alias_rejection(self):
        b, i, v = input_tensor('b', (71,)), input_tensor('i', (67,), 'i32'), input_tensor('v', (67,))
        kernel = Kernel('guards', b.scatter(i, v, reduction='add'))
        arrays = {'b': np.arange(71, dtype=np.float32), 'i': np.arange(67, dtype=np.int32) % 13,
                  'v': np.arange(67, dtype=np.float32)}
        arrays['i'][:4] = [-2147483648, -1, 71, 2147483647]
        for executable in self.check(kernel, arrays):
            with self.assertRaisesRegex(ValueError, 'overlap'): executable(**arrays, outputs=(arrays['b'],))
            output = np.full(135, -913., np.float32)
            scratch = np.full(executable.workspace_bytes + 128, 0xA5, np.uint8)
            for _ in range(2):
                expected = kernel.interpret(**arrays)[0]
                executable(**arrays, outputs=(output[32:-32],), workspace=scratch[64:-64])
                np.testing.assert_array_equal(output[32:-32], expected)
                np.testing.assert_array_equal(output[:32], -913.)
                np.testing.assert_array_equal(output[-32:], -913.)
                np.testing.assert_array_equal(scratch[:64], 0xA5)
                np.testing.assert_array_equal(scratch[-64:], 0xA5)
                arrays['b'] *= -1
                arrays['v'] += 1

    def test_machine_code_scatter(self):
        b, i, v = input_tensor('b', (71,)), input_tensor('i', (67,), 'i32'), input_tensor('v', (67,))
        kernel = Kernel('instructions', b.scatter(i, v, reduction='add'))
        for executable in self.check(kernel, {'b': np.zeros(71, np.float32), 'i': np.arange(67, dtype=np.int32),
                                               'v': np.ones(67, np.float32)}, engines=('sve',)):
            objdump = Path(self.compiler.identity['compiler']).with_name('llvm-objdump')
            assembly = subprocess.run([str(objdump), '-d', str(executable.library)], check=True, capture_output=True, text=True).stdout
            self.assertRegex(assembly, r'st1w\s+.*\[x\d+, z\d+\.')
            self.assertNotIn('smstart', assembly)

    def test_protected_workspace_and_output_pages(self):
        b, i, v = input_tensor('b', (17,)), input_tensor('i', (19,), 'i32'), input_tensor('v', (19,))
        kernel = Kernel('protected', b.scatter(i, v, reduction='add'))
        arrays = {'b': np.zeros(17, np.float32), 'i': np.arange(19, dtype=np.int32) % 17,
                  'v': np.ones(19, np.float32)}
        executables = self.check(kernel, arrays)
        for repeated in (False, True):
            arrays['i'][:] = 0 if repeated else np.arange(19, dtype=np.int32) % 17
            arrays['i'][:4] = [-2147483648, -1, 17, 2147483647]
            expected = kernel.interpret(**arrays)[0]
            for executable in executables:
                pid = os.fork()
                if pid == 0:
                    try:
                        page = mmap.PAGESIZE
                        libc = ctypes.CDLL(None, use_errno=True)
                        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                        pages = (executable.workspace_bytes + page - 1) // page
                        region = mmap.mmap(-1, (pages + 2) * page)
                        raw = np.ndarray(((pages + 2) * page,), np.uint8, buffer=region)
                        raw[:] = 0xA5
                        end = (pages + 1) * page
                        workspace = raw[end - executable.workspace_bytes:end]
                        if libc.mprotect(raw.ctypes.data, page, 0): os._exit(2)
                        if libc.mprotect(raw.ctypes.data + end, page, 0): os._exit(3)
                        output_region = mmap.mmap(-1, 3 * page)
                        output_raw = np.ndarray((3 * page,), np.uint8, buffer=output_region)
                        output = output_raw[2 * page - 68:2 * page].view(np.float32)
                        if libc.mprotect(output_raw.ctypes.data, page, 0): os._exit(4)
                        if libc.mprotect(output_raw.ctypes.data + 2 * page, page, 0): os._exit(5)
                        executable(**arrays, outputs=(output,), workspace=workspace)
                        np.testing.assert_array_equal(output, expected)
                        np.testing.assert_array_equal(raw[page:end - executable.workspace_bytes], 0xA5)
                        os._exit(0)
                    except BaseException: os._exit(6)
                _, status = os.waitpid(pid, 0)
                self.assertEqual(status, 0, f'protected scatter child failed: {status}')

    def test_empty_consumer_protected_inputs(self):
        b, i, v = input_tensor('b', (71,)), input_tensor('i', (67,), 'i32'), input_tensor('v', (67,))
        empty = input_tensor('empty', (0,), 'i32')
        kernel = Kernel('empty_consumer', b.scatter(i, v).gather(empty))
        arrays = {'b': np.ones(71, np.float32), 'i': np.zeros(67, np.int32),
                  'v': np.ones(67, np.float32), 'empty': np.empty(0, np.int32)}
        for executable in self.check(kernel, arrays):
            self.assertEqual(executable.workspace_bytes, 0)
            pid = os.fork()
            if pid == 0:
                try:
                    libc = ctypes.CDLL(None, use_errno=True)
                    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                    protected, regions = {}, []
                    for name, array in arrays.items():
                        region = mmap.mmap(-1, mmap.PAGESIZE)
                        regions.append(region)
                        protected[name] = np.ndarray(array.shape, array.dtype, buffer=region)
                        if libc.mprotect(protected[name].ctypes.data, mmap.PAGESIZE, 0): os._exit(2)
                    self.assertEqual(executable(**protected)[0].size, 0)
                    os._exit(0)
                except BaseException: os._exit(3)
            _, status = os.waitpid(pid, 0)
            self.assertEqual(status, 0, f'empty consumer accessed inputs: {status}')


if __name__ == '__main__': unittest.main()
