from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, block_scaled_matmul
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter


def target(bits=512):
    return Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', 'sme-f32f32', 'sme-i8i32'),
                  sve_bits=bits, sme_bits=bits)


class PanelPackingTests(unittest.TestCase):
    def test_schedule_contract_and_round_trip(self):
        for order in ('panel', 'panel-split'):
            schedule = Schedule(matrix_engine='sme', packing_order=order)
            self.assertEqual(Schedule(**schedule.to_dict()), schedule)
        self.assertEqual(Schedule().packing_order, 'source')
        for engine in ('scalar', 'sve'):
            for order in ('panel', 'panel-split'):
                with self.assertRaises(ValueError): Schedule(matrix_engine=engine, packing_order=order)
        for order in ('auto', '', 1, None):
            with self.assertRaises(ValueError): Schedule(matrix_engine='sme', packing_order=order)

    def test_int8_and_block_scaled_reject_option(self):
        a, b = input_tensor('a', (16, 32), 'i8'), input_tensor('b', (32, 32), 'i8')
        sa, sb = input_tensor('sa', (1, 1)), input_tensor('sb', (1, 2))
        for result in (a @ b, block_scaled_matmul(a, b, sa, sb, block=(16, 16, 32))):
            for order in ('panel', 'panel-split'):
                with self.assertRaises(NotImplementedError):
                    lower_sme(Kernel('reject', result), Schedule(matrix_engine='sme', packing_order=order), target())

    def test_same_workspace_and_numerical_body(self):
        for bits in (128, 256, 512, 1024, 2048):
            for m, k in ((1, 1), (3, 5), (15, 17), (17, 33), (65, 31), (0, 7), (7, 0)):
                a, b = input_tensor('a', (m, k)), input_tensor('b', (k, 19))
                kernel = Kernel('pack', a @ b)
                source = Schedule(matrix_engine='sme', tile=(bits // 32, bits // 16, 32))
                baseline = lower_sme(kernel, source, target(bits))
                for order in ('panel', 'panel-split'):
                    candidate = lower_sme(kernel, replace(source, packing_order=order), target(bits))
                    self.assertEqual(candidate.body, baseline.body)
                    self.assertEqual(candidate.workspace_bytes, baseline.workspace_bytes)
                    for emitter in (ArmCEmitter, ArmLLVMEmitter):
                        text = emitter().emit(candidate)
                        self.assertNotIn('cblas', text)

    def test_source_default_keeps_identical_emission(self):
        a, b = input_tensor('a', (33, 19)), input_tensor('b', (19, 65))
        kernel = Kernel('default', a @ b)
        default = lower_sme(kernel, Schedule(matrix_engine='sme'), target())
        explicit = lower_sme(kernel, Schedule(matrix_engine='sme', packing_order='source'), target())
        for emitter in (ArmCEmitter, ArmLLVMEmitter):
            self.assertEqual(emitter().emit(default), emitter().emit(explicit))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME environment')
class NativePanelPackingTests(unittest.TestCase):
    packing_order = 'panel'
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get('AKS_TEST_ARTIFACTS')
        cls.compiler = Compiler(cache_dir=str(Path(retained) / 'panel-packing') if retained else cls.temporary.name)
        cls.lanes = Target.host().sme_bits // 32
        cls.rng = np.random.default_rng(92417)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def check(self, kernel, inputs):
        schedule = Schedule(matrix_engine='sme', tile=(self.lanes, 4 * self.lanes, 7), packing_order=self.packing_order)
        expected = kernel.interpret(**inputs)[0]
        for backend in ('llvm', 'c'):
            executable = self.compiler.build(kernel, backend=backend, schedule=schedule)
            size = executable.workspace_bytes // 4
            storage = np.full(size + 32, 12345., np.float32)
            out = np.full(expected.size + 32, 54321., np.float32)
            actual = out[16:-16].reshape(expected.shape)
            for _ in range(2):
                executable(**inputs, outputs=(actual,), workspace=storage[16:-16])
                np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=3e-5)
                for guard in (storage[:16], storage[-16:]): np.testing.assert_array_equal(guard, 12345.)
                for guard in (out[:16], out[-16:]): np.testing.assert_array_equal(guard, 54321.)

    def test_shapes_layouts_and_guards(self):
        for m, n, k in ((1, 1, 1), (3, 5, 7), (15, 19, 16), (17, 65, 33), (32, 31, 29),
                        (65, 33, 17), (63, 67, 65), (17, 19, 0), (0, 19, 3), (17, 0, 3)):
            kernel = Kernel('panel', input_tensor('a', (m, k)) @ input_tensor('b', (k, n)))
            x = self.rng.normal(size=(m, k)).astype(np.float32)
            y = self.rng.normal(size=(k, n)).astype(np.float32)
            for a, b in ((x, y), (np.asfortranarray(x), np.asfortranarray(y)),
                         (x[::-1, ::-1], y[::-1, ::-1]), (np.broadcast_to(x[:1], x.shape), y)):
                with self.subTest(shape=(m, n, k), strides=(a.strides, b.strides)):
                    self.check(kernel, {'a': a, 'b': b})

    def test_indexed_transpose_and_fused_epilogue(self):
        a, b = input_tensor('a', (19, 34)), input_tensor('b', (66, 19))
        bias = input_tensor('bias', (17, 33))
        kernel = Kernel('panel_views', (a[:, ::2].T @ b[::2].T + bias).relu())
        self.check(kernel, {'a': self.rng.normal(size=(19, 68)).astype(np.float32)[:, ::-2],
                            'b': self.rng.normal(size=(132, 19)).astype(np.float32)[::-2],
                            'bias': np.asfortranarray(self.rng.normal(size=(17, 33)).astype(np.float32))})


class NativeSplitPanelPackingTests(NativePanelPackingTests):
    packing_order = 'panel-split'
