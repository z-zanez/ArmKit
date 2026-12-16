import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, kernel
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from aks.partition import partition
from test_indexed_reductions import cases


@kernel
def ordered_source(x):
    values, indices = x.topk(3)
    return values + 1, indices, x.sort(descending=False)[1]


def reference(values, axis, k=None, descending=False):
    work = np.moveaxis(values, axis, -1)
    n = work.shape[-1]
    count = n if k is None else k
    indices = np.empty(work.shape[:-1] + (count,), dtype='i4')
    output = np.empty(indices.shape, dtype=values.dtype)
    for coordinates in np.ndindex(work.shape[:-1]):
        row = work[coordinates].astype('f8')
        nan = np.isnan(row)
        keys = np.where(nan, 0., -row if descending else row)
        chosen = np.lexsort((np.arange(n), keys, ~nan))[:count]
        indices[coordinates] = chosen
        output[coordinates] = work[coordinates][chosen]
    return np.moveaxis(output, -1, axis), np.moveaxis(indices, -1, axis)


def assert_results(test, actual, expected):
    for got, want in zip(actual, expected):
        if want.dtype.name == 'bfloat16':
            got, want = got.astype('f4'), want.astype('f4')
        np.testing.assert_array_equal(got, want)
        if want.dtype.kind == 'f':
            np.testing.assert_array_equal(np.signbit(got[want == 0]), np.signbit(want[want == 0]))


class OrderingTests(unittest.TestCase):
    def test_contract_reference_roundtrip_and_top_one(self):
        for dtype in ('f16', 'bf16', 'f32', 'f64', 'i8', 'u8', 'i32'):
            values = cases(dtype, (7, 19))
            x = input_tensor('x', values.shape, dtype)
            for axis in (0, 1):
                for descending in (False, True):
                    for count in (None, 0, 1, 3, values.shape[axis]):
                        outputs = x.sort(axis, descending=descending) if count is None else x.topk(count, axis, largest=descending)
                        k = Kernel('order', outputs)
                        self.assertEqual(Kernel.from_json(k.to_json()).digest, k.digest)
                        actual = k.interpret(x=values)
                        assert_results(self, actual, reference(values, axis, count, descending))
                        if count == 1:
                            extremum = x.argmax(axis) if descending else x.argmin(axis)
                            np.testing.assert_array_equal(np.squeeze(actual[1], axis), Kernel('index', extremum).interpret(x=values)[0])

    def test_shape_validation_and_empty(self):
        x = input_tensor('x', ('B', 'N'))
        k = Kernel('order', x.topk(3))
        self.assertEqual(k.specialize({'B': 2, 'N': 5}).outputs[0].shape, (2, 3))
        with self.assertRaises(ValueError): k.specialize({'B': 2, 'N': 2})
        for shape in ((0,), (0, 3), (3, 0)):
            x = input_tensor('x', shape)
            k = Kernel('empty', x.sort())
            assert_results(self, k.interpret(x=np.empty(shape, 'f4')), reference(np.empty(shape, 'f4'), -1))
            self.assertEqual(lower(k).workspace_bytes, 0)
        x = input_tensor('x', (5,))
        for value in (-1, True, 1.5, 6):
            with self.assertRaises(ValueError): x.topk(value)
        with self.assertRaises(ValueError): x.sort(1)
        with self.assertRaises(TypeError): x.sort(descending=1)
        with self.assertRaises(TypeError): x.topk(2, largest=0)
        with self.assertRaises(TypeError): input_tensor('x', (3,), 'bool').sort()
        with self.assertRaises(ValueError): input_tensor('x', (2147483648,)).sort()

    def test_frontend_composition_and_single_sort_materialization(self):
        x = input_tensor('x', (7, 19))
        k = ordered_source.trace(x)
        values = cases('f32', (7, 19))
        a, ai = reference(values, 1, 3, True)
        _, bi = reference(values, 1)
        assert_results(self, k.interpret(x=values), (a + 1, ai, bi))
        def stages(instructions):
            return sum(('ordering_stage' in i.attrs) + stages(i.body) for i in instructions)
        both = lower(Kernel('both', x.sort()))
        only = lower(Kernel('only', x.sort()[0]))
        self.assertEqual(stages(both.body), 15)
        self.assertEqual(stages(both.body), stages(only.body))
        nested = Kernel('nested', x.sort()[1].topk(4))
        assert_results(self, nested.interpret(x=values), reference(bi, 1, 4, True))

    def test_parallel_keeps_full_ordered_axis(self):
        values = cases('f32', (7, 19))
        x = input_tensor('x', values.shape)
        for axis in (0, 1):
            k = Kernel('order', x.topk(3, axis))
            plan = partition(k, Schedule(threads=2, task_rows=3, task_axis=1 - axis))
            parts = [t.kernel.interpret(**t.bind({'x': values})) for t in plan.tasks]
            for i, expected in enumerate(k.interpret(x=values)):
                np.testing.assert_array_equal(np.concatenate([p[i] for p in parts], axis=1 - axis), expected)
            with self.assertRaisesRegex(NotImplementedError, 'ordering axis'):
                partition(k, Schedule(threads=2, task_axis=axis))

    def test_scalar_sve_emitters_and_legality(self):
        for bits in (128, 384, 512):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            for dtype in ('f16', 'bf16', 'f32', 'i8', 'u8', 'i32'):
                x = input_tensor('x', (2, 3, 19), dtype)
                k = Kernel('order', x.topk(2, 1))
                scalar = lower(k)
                sve = lower_sve(k, Schedule(matrix_engine='sve', tile=(1, bits // 32, 1), workspace_reuse=True), target)
                for emitter in (CEmitter, LLVMEmitter): self.assertNotIn('qsort', emitter().emit(scalar))
                for emitter, symbol in ((VectorCEmitter, 'svld1_gather_s32index'),
                                        (VectorLLVMEmitter, 'llvm.masked.gather')):
                    text = emitter().emit(sve)
                    self.assertIn(symbol, text)
                    self.assertNotIn('cblas', text)
        with self.assertRaises(NotImplementedError): lower(k, Schedule(math_mode='fast'))

    def test_nonpreset_selection_normalization(self):
        from examples.topk_normalization import selected_probabilities
        graph = selected_probabilities.trace(input_tensor('scores', (7, 67)))
        values = np.random.default_rng(101).integers(-3, 4, (7, 67)).astype('f4')
        indices, weights = graph.interpret(scores=values)
        chosen = np.argsort(-values, axis=-1, kind='stable')[:, :5].astype('i4')
        selected = np.take_along_axis(values, chosen, axis=-1)
        expected = np.exp(selected - selected.max(axis=-1, keepdims=True))
        expected /= expected.sum(axis=-1, keepdims=True)
        np.testing.assert_array_equal(indices, chosen)
        np.testing.assert_allclose(weights, expected, rtol=3e-6, atol=3e-7)
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        p = lower_sve(graph, Schedule(matrix_engine='sve', tile=(2, 16, 1), workspace_reuse=True), target)
        for emitter in (VectorCEmitter, VectorLLVMEmitter):
            text = emitter().emit(p)
            self.assertNotIn('qsort', text)
            self.assertNotIn('cblas', text)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm ordering job required')
class NativeOrderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'ordering'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_all_types_layouts_directions_and_workspaces(self):
        for dtype in ('f16', 'bf16', 'f32', 'f64', 'i8', 'u8', 'i32'):
            values = cases(dtype, (7, 19))
            x = input_tensor('x', values.shape, dtype)
            for engine in ('scalar', 'sve') if dtype != 'f64' else ('scalar',):
                for axis, descending in ((0, False), (1, True)):
                    k = Kernel('order', x.sort(axis, descending=descending))
                    for backend in ('c', 'llvm'):
                        for reuse in (False, True):
                            schedule = Schedule(workspace_reuse=reuse) if engine == 'scalar' else Schedule(
                                matrix_engine='sve', tile=(2, self.target.sve_bits // 32, 1), workspace_reuse=reuse)
                            exe = self.compiler.build(k, schedule=schedule, backend=backend)
                            workspace = np.full(exe.workspace_bytes + 128, 0xA5, 'u1')
                            for array in (values, values[::-1, ::-1], np.broadcast_to(values[3], values.shape)):
                                actual = exe(x=array, workspace=workspace[64:-64])
                                assert_results(self, actual, reference(array, axis, descending=descending))
                                np.testing.assert_array_equal(workspace[:64], 0xA5)
                                np.testing.assert_array_equal(workspace[-64:], 0xA5)

    def test_short_tail_empty_and_parallel_aot(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        from unittest.mock import patch
        for n in (0, 1, 3, 16, 17, 33, 65):
            x = input_tensor('x', (3, n))
            values = np.random.default_rng(n).integers(-3, 4, (3, n)).astype('f4')
            k = Kernel('order', x.topk(min(n, 3)))
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
                for backend in ('llvm', 'c'):
                    schedule = Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1),
                                        threads=2, task_rows=2, workspace_reuse=True)
                    exe = self.compiler.build(k, schedule=schedule, backend=backend, pool=pool)
                    bundle = export_bundle(exe, self.root / f'aot-{n}-{backend}')
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('no AOT compilation')):
                        loaded = OperatorBundle(bundle).load(pool=pool)
                        launch = loaded.prepare_launch(x=values)
                        for factor in (1, -2):
                            values *= factor
                            assert_results(self, launch(), reference(values, 1, min(n, 3), True))


if __name__ == '__main__': unittest.main()
