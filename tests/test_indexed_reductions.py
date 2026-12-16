import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, kernel
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from aks.partition import partition


@kernel
def extrema_indices(x):
    return x.argmax(-1), x.argmin(0, keepdims=True)


def cases(dtype, shape=(7, 67)):
    rng = np.random.default_rng(101)
    if dtype in ('i8', 'u8', 'i32'):
        storage = {'i8': 'i1', 'u8': 'u1', 'i32': 'i4'}[dtype]
        info = np.iinfo(storage)
        values = rng.integers(max(info.min, -50), 50, shape).astype(storage)
        values[0] = info.min
        values[1] = info.max
        values[2, (1, shape[1] - 1)] = info.max
        values[3, (1, shape[1] - 1)] = info.min
    else:
        storage = input_tensor('x', (), dtype).dtype.numpy_name
        values = rng.standard_normal(shape).astype(storage)
        values[0] = -0.
        values[0, 1::2] = 0.
        values[1] = -np.inf
        values[2] = np.inf
        values[3, (1, shape[1] - 1)] = np.nan
        values[4, (2, shape[1] - 2)] = 100.
        values[5, (3, shape[1] - 3)] = -100.
        values[6, shape[1] - 1] = np.nan
    return values


class IndexedReductionTests(unittest.TestCase):
    def test_contract_special_values_and_serialization(self):
        for dtype in ('f16', 'bf16', 'f32', 'f64', 'i8', 'u8', 'i32'):
            values = cases(dtype)
            x = input_tensor('x', values.shape, dtype)
            for op in ('argmax', 'argmin'):
                for axis in (0, 1, -1):
                    for keep in (False, True):
                        k = Kernel('index', getattr(x, op)(axis, keep))
                        self.assertEqual(k.outputs[0].dtype.value, 'i32')
                        restored = Kernel.from_json(k.to_json())
                        self.assertEqual(k.digest, restored.digest)
                        reference = values.astype('f4') if dtype == 'bf16' else values
                        expected = getattr(np, op)(reference, axis=axis, keepdims=keep)
                        np.testing.assert_array_equal(restored.interpret(x=values)[0], expected)
            if x.dtype.floating:
                maximum, minimum = Kernel('special', (x.argmax(), x.argmin())).interpret(x=values)
                np.testing.assert_array_equal(maximum[[0, 1, 2, 3, 4, 6]], [0, 0, 0, 1, 2, 66])
                np.testing.assert_array_equal(minimum[[0, 1, 2, 3, 5, 6]], [0, 0, 0, 1, 3, 66])

    def test_empty_index_limits_and_dynamic_specialization(self):
        for n in (0, 2147483648):
            with self.assertRaisesRegex(ValueError, 'extent'):
                input_tensor('x', (2, n)).argmax()
        x = input_tensor('x', ('M', 'N'))
        k = Kernel('dynamic', x.argmin())
        with self.assertRaises(ValueError): k.specialize({'M': 2, 'N': 0})
        self.assertEqual(k.specialize({'M': 0, 'N': 3}).outputs[0].shape, (0,))
        empty = input_tensor('e', (0, 7))
        self.assertEqual(Kernel('empty', empty.argmax()).interpret(e=np.empty((0, 7), 'f4'))[0].shape, (0,))
        for op in ('argmax', 'argmin'):
            with self.assertRaises(ValueError): getattr(input_tensor('x', (3,)), op)(1)
            with self.assertRaises(TypeError): getattr(input_tensor('x', (3,)), op)(keepdims=1)
            with self.assertRaises(TypeError): getattr(input_tensor('x', (3,), 'bool'), op)()
        self.assertEqual(input_tensor('x', (2147483647,)).argmax().shape, ())

    def test_frontend_and_composition(self):
        x = input_tensor('x', (7, 67))
        k = extrema_indices(x)
        if not isinstance(k, Kernel): k = Kernel('frontend_indices', k)
        self.assertEqual([n.op for n in k.outputs], ['argmax', 'argmin'])
        values = cases('f32')
        nested = Kernel('nested', (x.T.argmax(0).argmin(), x[:, ::-1].argmax() + 1))
        expected = (np.argmin(np.argmax(values.T, axis=0)), np.argmax(values[:, ::-1], axis=1) + 1)
        for actual, wanted in zip(nested.interpret(x=values), expected):
            np.testing.assert_array_equal(actual, wanted)

    def test_scalar_pair_lowering_and_fast_rejection(self):
        for dtype in ('f16', 'bf16', 'f32', 'f64', 'i8', 'u8', 'i32'):
            x = input_tensor('x', (7, 67), dtype)
            k = Kernel('index', (x.argmax(), x.argmin(0)))
            p = lower(k)
            c, llvm = CEmitter().emit(p), LLVMEmitter().emit(p)
            self.assertIn('int32_t', c)
            self.assertIn('phi i32', llvm)
            if x.dtype.floating: self.assertIn('fcmp oeq', llvm)
            self.assertNotIn('cblas', c + llvm)
            with self.assertRaisesRegex(NotImplementedError, 'strict'):
                lower(k, Schedule(math_mode='fast'))

    def test_sve_types_axes_vector_lengths_and_tails(self):
        for bits in (128, 256, 384, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = Schedule(matrix_engine='sve', tile=(2, bits // 16, 1))
            for dtype in ('f16', 'bf16', 'f32', 'i8', 'u8', 'i32'):
                for shape in ((1,), (bits // 32 + 1,), (7, 67), (2, 3, 17)):
                    x = input_tensor('x', shape, dtype)
                    for axis in range(len(shape)):
                        p = lower_sve(Kernel('indices', (x.argmax(axis), x.argmin(axis, True))), schedule, target)
                        c, llvm = VectorCEmitter().emit(p), VectorLLVMEmitter().emit(p)
                        if len(shape) != 2 or axis != 0:
                            self.assertIn('svminv_s32', c)
                            self.assertIn('llvm.aarch64.sve.sminv.nxv4i32', llvm)
                        self.assertIn('svsel_s32', c)
                        self.assertNotIn('cblas', c + llvm)
        with self.assertRaises(NotImplementedError):
            lower_sve(Kernel('double', input_tensor('x', (3,), 'f64').argmax()), schedule, target)

    def test_parallel_preserves_global_reduction_indices(self):
        values = cases('f32')
        x = input_tensor('x', values.shape)
        for axis in (0, 1):
            k = Kernel('parallel', (x.argmax(axis), x.argmin(axis)))
            plan = partition(k, Schedule(threads=2, task_rows=3))
            parts = [task.kernel.interpret(**task.bind({'x': values})) for task in plan.tasks]
            for i, expected in enumerate(k.interpret(x=values)):
                np.testing.assert_array_equal(np.concatenate([p[i] for p in parts]), expected)
        with self.assertRaisesRegex(NotImplementedError, 'reduced dimension'):
            partition(Kernel('dependent', x.argmax(0, True)), Schedule(threads=2))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm correctness job required')
class NativeIndexedReductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'indexed-reductions'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_native_types_axes_strides_special_values_and_guards(self):
        for dtype in ('f16', 'bf16', 'f32', 'f64', 'i8', 'u8', 'i32'):
            values = cases(dtype)
            for engine in ('scalar', 'sve') if dtype != 'f64' else ('scalar',):
                schedule = Schedule() if engine == 'scalar' else Schedule(matrix_engine='sve', tile=(2, self.target.sve_bits // 16, 1), workspace_reuse=True)
                x = input_tensor('x', values.shape, dtype)
                k = Kernel('indices', (x.argmax(), x.argmin(0, True), x.T.argmax(0).argmin()))
                for backend in ('c', 'llvm'):
                    exe = self.compiler.build(k, backend=backend, schedule=schedule)
                    workspace = np.full(exe.workspace_bytes + 128, 0xA5, 'u1')
                    for array in (values, values[::-1, ::-1], np.broadcast_to(values[3], values.shape)):
                        expected = k.interpret(x=array)
                        guards = [np.full(e.size + 32, -123456, 'i4') for e in expected]
                        outputs = tuple(g[16:-16].reshape(e.shape) for g, e in zip(guards, expected))
                        exe(x=array, outputs=outputs, workspace=workspace[64:-64])
                        for got, wanted, guard in zip(outputs, expected, guards):
                            np.testing.assert_array_equal(got, wanted)
                            np.testing.assert_array_equal(guard[:16], -123456)
                            np.testing.assert_array_equal(guard[-16:], -123456)
                        np.testing.assert_array_equal(workspace[:64], 0xA5)
                        np.testing.assert_array_equal(workspace[-64:], 0xA5)

    def test_parallel_and_aot_reuse(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        x = input_tensor('x', (7, 67))
        k = Kernel('parallel_indices', (x.argmax(), x.argmin()))
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                schedule = Schedule(matrix_engine='sve', tile=(2, self.target.sve_bits // 32, 1), threads=2, task_rows=3)
                exe = self.compiler.build(k, backend=backend, schedule=schedule, pool=pool)
                bundle = export_bundle(exe, self.root / ('aot-' + backend))
                with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT cannot compile')):
                    loaded = OperatorBundle(bundle).load(pool=pool)
                    values = cases('f32')
                    launch = loaded.prepare_launch(x=values)
                    for factor in (1, -1, 2):
                        values *= factor
                        for actual, expected in zip(launch(), k.interpret(x=values)):
                            np.testing.assert_array_equal(actual, expected)

    def test_sve_short_empty_and_higher_rank_axes(self):
        lanes = self.target.sve_bits // 32
        rng = np.random.default_rng(113)
        for shape in ((1,), (lanes - 1,), (lanes,), (lanes + 1,), (0, 7), (2, 3, lanes + 1)):
            x = input_tensor('x', shape)
            outputs = tuple(getattr(x, op)(axis, keep) for axis, size in enumerate(shape) if size
                            for op in ('argmax', 'argmin') for keep in (False, True))
            k = Kernel('rank_indices', outputs)
            values = rng.standard_normal(shape).astype('f4')
            if values.size: values.flat[-1] = np.nan
            for backend in ('llvm', 'c'):
                schedule = Schedule(matrix_engine='sve', tile=(2, 2 * lanes, 1), workspace_reuse=True)
                exe = self.compiler.build(k, backend=backend, schedule=schedule)
                for actual, expected in zip(exe(x=values), k.interpret(x=values)):
                    np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__': unittest.main()
