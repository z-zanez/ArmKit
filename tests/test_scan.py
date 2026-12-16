import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, bfloat16_dtype, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from aks.partition import partition


def reference(values, axis, exclusive=False, reverse=False):
    dtype = 'f4' if values.dtype.name in ('float16', 'bfloat16') else ('i4' if values.dtype.kind in 'iu' else values.dtype)
    source = np.flip(values, axis) if reverse else values
    zero_shape = list(values.shape)
    zero_shape[axis] = 1
    prefixes = np.cumsum(np.concatenate((np.zeros(zero_shape, dtype), source.astype(dtype)), axis=axis), axis=axis, dtype=dtype)
    key = [slice(None)] * values.ndim
    key[axis] = slice(0, values.shape[axis]) if exclusive else slice(1, None)
    result = prefixes[tuple(key)]
    return np.flip(result, axis) if reverse else result


def instructions(body):
    for ins in body:
        yield ins
        yield from instructions(ins.body)


class ScanTests(unittest.TestCase):
    def test_composed_example_specializes_and_emits_without_new_lowering(self):
        from examples.prefix_normalization import make_kernel
        kernel = make_kernel().specialize({'B': 3, 'T': 7, 'D': 33})
        observed = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        program = lower_sve(kernel, schedule, observed)
        for emitter in (ArmCEmitter, ArmLLVMEmitter): self.assertNotIn('cblas', emitter().emit(program))

    def test_shapes_axes_modes_types_and_reference(self):
        for dtype in ('i8', 'u8', 'i32', 'f16', 'f32', 'f64'):
            storage = {'i8': 'i1', 'u8': 'u1', 'i32': 'i4', 'f16': 'f2', 'f32': 'f4', 'f64': 'f8'}[dtype]
            values = np.arange(2 * 3 * 5).reshape(2, 3, 5).astype(storage)
            x = input_tensor('x', values.shape, dtype)
            for axis in range(3):
                for exclusive in (False, True):
                    for reverse in (False, True):
                        node = x.cumsum(axis - 3, exclusive=exclusive, reverse=reverse)
                        kernel = Kernel('scan', node)
                        self.assertEqual(node.shape, x.shape)
                        self.assertEqual(node.dtype, x.dtype.accumulator)
                        np.testing.assert_array_equal(kernel.interpret(x=values)[0], reference(values, axis, exclusive, reverse))
                        self.assertEqual(Kernel.from_json(kernel.to_json()).digest, kernel.digest)

    def test_empty_axes_and_symbolic_specialization(self):
        for shape in ((0,), (0, 5), (3, 0), (2, 0, 4)):
            values = np.empty(shape, 'f4')
            for axis in range(len(shape)):
                kernel = Kernel('empty', input_tensor('x', shape).cumsum(axis, exclusive=True, reverse=True))
                actual = kernel.interpret(x=values)[0]
                self.assertEqual(actual.shape, shape)
                self.assertEqual(lower(kernel).workspace_bytes, 0)
        kernel = Kernel('symbolic', input_tensor('x', ('M', 'N'), 'i8').cumsum(1))
        concrete = kernel.specialize({'M': 3, 'N': 5})
        self.assertEqual(concrete.outputs[0].shape, (3, 5))
        values = np.ones((3, 5), 'i1')
        np.testing.assert_array_equal(kernel.interpret(x=values)[0], reference(values, 1))

    def test_legality_and_serialized_contract(self):
        x = input_tensor('x', (3, 5))
        for axis in (True, 2, -3, 1.0):
            with self.assertRaises(ValueError): x.cumsum(axis)
        for options in ({'exclusive': 1}, {'reverse': 'yes'}):
            with self.assertRaises(TypeError): x.cumsum(**options)
        with self.assertRaises(ValueError): input_tensor('scalar', ()).cumsum()
        with self.assertRaises(TypeError): input_tensor('mask', (3,), 'bool').cumsum()
        kernel = Kernel('mode', x.cumsum())
        with self.assertRaisesRegex(NotImplementedError, 'ordered scan'): lower(kernel, Schedule(math_mode='fast'))
        for attr, value in (('axis', 5), ('exclusive', 1), ('reverse', 'false'), ('unknown', True)):
            data = kernel.to_dict()
            data['nodes'][-1]['attrs'][attr] = value
            with self.assertRaises((ValueError, TypeError)): Kernel.from_json(json.dumps(data))

    def test_order_initial_zero_special_values_and_overflow(self):
        cases = (np.array([1e20, 1, -1e20, 2], 'f4'), np.array([-0., 0., np.inf, -np.inf, np.nan], 'f4'),
                 np.array([2147483647, 1, -1, -2147483648], 'i4'))
        for values in cases:
            x = input_tensor('x', values.shape, 'i32' if values.dtype.kind == 'i' else 'f32')
            for exclusive in (False, True):
                for reverse in (False, True):
                    with np.errstate(invalid='ignore', over='ignore'):
                        actual = Kernel('ordered', x.cumsum(exclusive=exclusive, reverse=reverse)).interpret(x=values)[0]
                        expected = reference(values, 0, exclusive, reverse)
                    np.testing.assert_array_equal(actual, expected)
                    if values.dtype.kind == 'f':
                        np.testing.assert_array_equal(np.signbit(actual[expected == 0]), np.signbit(expected[expected == 0]))

    def test_linear_work_materialization_cse_and_both_emitters(self):
        counts = []
        for size in (7, 1025):
            x = input_tensor('x', (3, size))
            scan = x.cumsum(1)
            kernel = Kernel('compose', (scan + x.cumsum(1), scan.sum(1)))
            program = lower(kernel)
            self.assertEqual(program.workspace_bytes, (3 * size * 4 + 63) // 64 * 64)
            first_stage = program.body[0]
            steps = list(instructions(first_stage.body))
            self.assertEqual(sum(i.op == 'reduce' for i in steps), 1)
            self.assertEqual(sum(i.op == 'load' for i in steps), 1)
            self.assertEqual(sum(i.op == 'workspace_store' for i in steps), 1)
            counts.append(len(steps))
            for emitter in (CEmitter, LLVMEmitter): self.assertNotIn('cblas', emitter().emit(program))
        self.assertEqual(*counts)

    def test_composed_transposes_nested_scans_and_sve_lowering(self):
        values = np.arange(3 * 5 * 17, dtype='f4').reshape(3, 5, 17)
        x = input_tensor('x', values.shape)
        kernel = Kernel('nested', ((x + 1).cumsum(0).cumsum(1, reverse=True) * 2).transpose(2, 0, 1))
        expected = reference(reference(values + 1, 0), 1, reverse=True) * 2
        np.testing.assert_array_equal(kernel.interpret(x=values)[0], expected.transpose(2, 0, 1))
        for bits in (128, 512, 2048):
            observed = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = Schedule(matrix_engine='sve', tile=(1, bits // 32, 1))
            for axis in range(3):
                for dtype in ('i8', 'u8', 'i32', 'f16', 'bf16', 'f32'):
                    node = input_tensor('x', values.shape, dtype).cumsum(axis, exclusive=True, reverse=True)
                    program = lower_sve(Kernel('scan', node), schedule, observed)
                    reductions = [i for i in instructions(program.body[0].body) if i.op == 'reduce']
                    self.assertEqual(len(reductions), 1)
                    self.assertEqual(reductions[0].attrs['acc'].dtype.startswith('v'), axis != 2)
                    for emitter in (ArmCEmitter, ArmLLVMEmitter): self.assertNotIn('cblas', emitter().emit(program))

    def test_parallel_cut_respects_scan_dependency(self):
        x = input_tensor('x', (7, 19))
        values = np.arange(7 * 19, dtype='f4').reshape(7, 19)
        for reverse in (False, True):
            kernel = Kernel('rows', x.cumsum(1, reverse=reverse) + 1)
            plan = partition(kernel, Schedule(threads=2, task_rows=3))
            results = [t.kernel.interpret(**t.bind({'x': values}))[0] for t in plan.tasks]
            np.testing.assert_array_equal(np.concatenate(results), reference(values, 1, reverse=reverse) + 1)
        for expression in (x.cumsum(0), x.T.cumsum(1).T):
            with self.assertRaisesRegex(NotImplementedError, 'scan dependency'):
                partition(Kernel('dependent', expression), Schedule(threads=2))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'scan'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check(self, values, dtype, axis, exclusive, reverse, *, engine='scalar'):
        kernel = Kernel('native_scan', input_tensor('x', values.shape, dtype).cumsum(axis, exclusive=exclusive, reverse=reverse))
        schedule = Schedule() if engine == 'scalar' else Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1))
        expected = reference(values, axis, exclusive, reverse)
        for backend in ('llvm', 'c'):
            executable = self.compiler.build(kernel, schedule=schedule, backend=backend)
            backing = np.full(expected.size + 32, 12345, dtype=expected.dtype)
            out = backing[16:-16].reshape(expected.shape)
            scratch = np.full(executable.workspace_bytes + 128, 165, 'u1')
            before = values.copy()
            call = executable.prepare(x=values, outputs=(out,), workspace=scratch[64:-64])
            for _ in range(2):
                out.fill(12345)
                call()
                np.testing.assert_array_equal(out, expected)
                if expected.dtype.kind == 'f':
                    np.testing.assert_array_equal(np.signbit(out[expected == 0]), np.signbit(expected[expected == 0]))
            np.testing.assert_array_equal(values, before)
            np.testing.assert_array_equal(backing[:16], 12345)
            np.testing.assert_array_equal(backing[-16:], 12345)
            np.testing.assert_array_equal(scratch[:64], 165)
            np.testing.assert_array_equal(scratch[-64:], 165)

    def test_all_types_axes_modes_views_both_engines(self):
        types = [('i8', 'i1'), ('u8', 'u1'), ('i32', 'i4'), ('f16', 'f2'), ('f32', 'f4'), ('f64', 'f8')]
        if importlib.util.find_spec('ml_dtypes'): types.append(('bf16', bfloat16_dtype()))
        for dtype, storage in types:
            base = (np.arange(2 * 3 * 34).reshape(2, 3, 34) % 11).astype(storage)
            values = base[:, ::-1, ::2]
            for axis in range(3):
                for exclusive, reverse in ((False, False), (True, True)):
                    for engine in (('scalar',) if dtype == 'f64' else ('scalar', 'sve')):
                        self.check(values, dtype, axis, exclusive, reverse, engine=engine)

    def test_order_overflow_special_values_and_empty(self):
        for dtype, values in (('f32', np.array([1e20, 1, -1e20, -0., 2, np.inf, -np.inf, np.nan], 'f4')),
                ('i32', np.array([2147483647, 1, -1, -2147483648, 0, 1, 2, 3], 'i4'))):
            for shape in ((1, 8), (8, 1)):
                for exclusive in (False, True):
                    for reverse in (False, True):
                        for engine in ('scalar', 'sve'):
                            with np.errstate(invalid='ignore', over='ignore'):
                                self.check(values.reshape(shape), dtype, 1 if shape[0] == 1 else 0, exclusive, reverse, engine=engine)
        for shape in ((0, 17), (3, 0)):
            for engine in ('scalar', 'sve'):
                self.check(np.empty(shape, 'f4'), 'f32', 1, True, True, engine=engine)

    def test_fused_nested_scan_parallel_replay_and_bundle(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        x = input_tensor('x', (9, 3, 19))
        first = (x + 1).cumsum(1)
        kernel = Kernel('fused_scan', (first.cumsum(2, exclusive=True, reverse=True) * 2, first.sum(2)))
        values = (np.arange(9 * 3 * 19).reshape(9, 3, 19) % 13).astype('f4')
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='compact'), compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    schedule = Schedule(threads=2, task_rows=4, matrix_engine=engine,
                        tile=(1, self.target.sve_bits // 32, 1) if engine == 'sve' else (16, 32, 32))
                    executable = self.compiler.build(kernel, schedule=schedule, backend=backend, pool=pool)
                    call = executable.prepare_launch(x=values)
                    path = self.root / ('bundle-' + backend + engine)
                    export_bundle(executable, path)
                    loaded = OperatorBundle(path).load(pool=pool).prepare_launch(x=values)
                    for sign in (1, -1):
                        values *= sign
                        prefix = reference(values + 1, 1)
                        expected = (reference(prefix, 2, exclusive=True, reverse=True) * 2, prefix.sum(2))
                        for prepared in (call, loaded):
                            for actual, ref in zip(prepared(), expected): np.testing.assert_array_equal(actual, ref)

    def test_widened_inputs_preserve_accumulator_precision(self):
        types = [('f16', np.float16, 2048)]
        if importlib.util.find_spec('ml_dtypes'): types.append(('bf16', bfloat16_dtype(), 256))
        for dtype, storage, initial in types:
            values = np.ones((257, 17), storage)
            values[0] = initial
            for array, axis in ((values, 0), (values.T, 1)):
                for engine in ('scalar', 'sve'):
                    self.check(array, dtype, axis, False, False, engine=engine)

    def test_scan_scatter_and_empty_reduction_dependencies(self):
        x, indices, updates = input_tensor('x', (17,)), input_tensor('indices', (19,), 'i32'), input_tensor('updates', (19,))
        kernel = Kernel('scan_scatter', x.cumsum().scatter(indices, updates, reduction='add').cumsum(reverse=True))
        values = np.arange(17, dtype='f4')
        ids = np.arange(19, dtype='i4') % 17
        delta = np.arange(19, dtype='f4') / 8
        temporary = reference(values, 0)
        np.add.at(temporary, ids, delta)
        expected = reference(temporary, 0, reverse=True)
        empty = Kernel('empty_scan_reduce', input_tensor('empty', (3, 0)).cumsum(1).sum(1))
        for backend in ('llvm', 'c'):
            for engine in ('scalar', 'sve'):
                schedule = Schedule() if engine == 'scalar' else Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1))
                executable = self.compiler.build(kernel, backend=backend, schedule=schedule)
                np.testing.assert_array_equal(executable(x=values, indices=ids, updates=delta)[0], expected)
                executable = self.compiler.build(empty, backend=backend, schedule=schedule)
                np.testing.assert_array_equal(executable(empty=np.empty((3, 0), 'f4'))[0], np.zeros(3, 'f4'))


if __name__ == '__main__': unittest.main()
