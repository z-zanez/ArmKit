import unittest
from unittest.mock import patch
from dataclasses import replace
import os
from pathlib import Path
import tempfile

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from tests.test_scan import instructions


def target(bits=512):
    return Target('aarch64-linux-gnu', features=('sme', 'sve', 'sve2', 'sme-f32f32'),
                  sme_bits=bits, sve_bits=bits)


def make_kernel(shape, epilogue=False):
    m, n, k = shape
    result = input_tensor('a', (m, k)) @ input_tensor('b', (k, n))
    if epilogue:
        result = result * .5 + input_tensor('bias', (n,)) + input_tensor('row_bias', (m, 1))
    return Kernel('fp32_grid', result)


class FP32GridTests(unittest.TestCase):
    def test_shared_operands_and_workspace(self):
        for bits in (128, 256, 512, 2048):
            lanes = bits // 32
            kernel = make_kernel((4 * lanes + 1, 4 * lanes + 1, 35))
            original = lower_sme(kernel, Schedule(matrix_engine='sme', tile=(lanes, 4 * lanes, 7)), target(bits))
            for mr, nr in ((2, 1), (2, 2), (3, 1), (4, 1)):
                program = lower_sme(kernel, Schedule(matrix_engine='sme', tile=(mr * lanes, nr * lanes, 7)), target(bits))
                validate_preparations(program)
                ops = list(instructions(program.body))
                self.assertEqual(sum(i.op == 'arm_mopa' for i in ops), mr * nr)
                self.assertEqual(sum(i.op == 'arm_packed_load' for i in ops), mr + nr)
                self.assertEqual(program.workspace_bytes, original.workspace_bytes)
                for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(program)

    def test_legacy_path_and_illegal_grids(self):
        kernel = make_kernel((33, 65, 35))
        with patch('aks.sme_fp32_grid.lower_grid', side_effect=AssertionError('legacy changed')):
            lower_sme(kernel, Schedule(matrix_engine='sme', tile=(16, 64, 7)), target())
        for tile in ((17, 16, 7), (32, 48, 7), (80, 16, 7)):
            with self.assertRaises(ValueError): lower_sme(kernel, Schedule(matrix_engine='sme', tile=tile), target())

    def test_composed_packing_traversal_and_outlining(self):
        for order in ('row-major', 'column-major'):
            for packing in ('source', 'panel', 'panel-split'):
                for outline in (False, True):
                    schedule = Schedule(matrix_engine='sme', tile=(32, 32, 7), pack_rhs=True,
                        packing_order=packing, tile_order=order, outline_tiles=outline, output_layout='strided')
                    program = lower_sme(make_kernel((33, 65, 35), True), schedule, target())
                    validate_preparations(program)
                    for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(program)

    def test_work_profile_counts_padded_grid(self):
        from aks.work_profile import _compute_work
        schedule = Schedule(matrix_engine='sme', tile=(32, 32, 7))
        work = _compute_work(make_kernel((35, 19, 17)), schedule, target())
        self.assertEqual(work['sme_outer_products'], 2 * 4 * 17)
        self.assertEqual(work['za_row_exports'], 35 * 2)
        self.assertEqual(work['za_zeroes'], 2)
        self.assertEqual(work['partial_sum_bytes'], 0)
        for shape in ((0, 19, 17), (35, 0, 17)):
            self.assertTrue(all(value == 0 for value in
                _compute_work(make_kernel(shape), schedule, target()).values()))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME machine')
class NativeFP32GridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'fp32-grid'
        cls.compiler = Compiler(cache_dir=cls.root / 'kernels')
        cls.lanes = Target.host().sme_bits // 32

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_grids_tails_strides_epilogues_and_empty(self):
        for shape in ((1, 1, 1), (17, 19, 35), (65, 33, 67), (7, 9, 0), (0, 7, 3), (5, 0, 3)):
            m, n, k = shape
            rng = np.random.default_rng(91)
            values = dict(a=rng.normal(size=(m, k)).astype('f4').T.copy().T[:, ::-1],
                          b=rng.normal(size=(k, n)).astype('f4')[:, ::-1],
                          bias=rng.normal(size=n).astype('f4'), row_bias=rng.normal(size=(m, 1)).astype('f4'))
            kernel = make_kernel(shape, True)
            expected = kernel.interpret(**values)[0]
            for backend in ('llvm', 'c'):
                base = Schedule(matrix_engine='sme', tile=(self.lanes, self.lanes * 4, 7))
                original = self.compiler.build(kernel, backend=backend, schedule=base)(**values)[0].copy()
                for mr, nr in ((2, 1), (2, 2), (3, 1), (4, 1)):
                    for order in ('row-major', 'column-major'):
                        schedule = replace(base, tile=(mr * self.lanes, nr * self.lanes, 7),
                            tile_order=order, pack_rhs=order == 'column-major', packing_order='panel-split')
                        exe = self.compiler.build(kernel, backend=backend, schedule=schedule)
                        scratch = np.full(exe.workspace_bytes + 128, 165, 'u1')
                        owner = np.full(m * n + 32, 12345, 'f4')
                        result = owner[16:-16].reshape(m, n)
                        before = {key: value.tobytes() for key, value in values.items()}
                        exe(**values, outputs=(result,), workspace=scratch[64:-64])
                        np.testing.assert_array_equal(result.view('u4'), original.view('u4'))
                        np.testing.assert_allclose(result, expected, rtol=3e-5, atol=3e-5)
                        for guard in (owner[:16], owner[-16:]): np.testing.assert_array_equal(guard, 12345)
                        for guard in (scratch[:64], scratch[-64:]): np.testing.assert_array_equal(guard, 165)
                        self.assertEqual(before, {key: value.tobytes() for key, value in values.items()})

    def test_parallel_shared_packing_and_aot_replay(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        m, n, k = 65, 67, 17
        kernel = make_kernel((m, n, k))
        values = dict(a=np.ones((m, k), 'f4'), b=np.ones((k, n), 'f4'))
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='compact'), compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                for shared in (False, True):
                    schedule = Schedule(matrix_engine='sme', tile=(2 * self.lanes, 2 * self.lanes, 7),
                        threads=2, task_shape=(48, 48), pack_rhs=True, shared_packing=shared,
                        output_layout='strided')
                    exe = self.compiler.build(kernel, backend=backend, schedule=schedule, pool=pool)
                    path = self.root / ('aot-' + backend + '-' + str(shared))
                    export_bundle(exe, path)
                    owner = np.full((m + 2, 2 * n + 2), 12345, 'f4')
                    out = owner[1:-1, 1:-1:2]
                    mask = np.ones(owner.shape, bool)
                    mask[1:-1, 1:-1:2] = False
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                        loaded = OperatorBundle(path).load(pool=pool)
                        prepared = loaded.prepare_launch(**values, outputs=(out,))
                        for number in (1, -2):
                            values['a'].fill(number)
                            prepared()
                            np.testing.assert_array_equal(out, number * k)
                            np.testing.assert_array_equal(owner[mask], 12345)

    def test_outlined_and_grouped_tiles(self):
        shape = (35, 19, 17)
        rng = np.random.default_rng(113)
        values = dict(a=rng.integers(-4, 5, (35, 17)).astype('f4'),
                      b=rng.integers(-4, 5, (17, 19)).astype('f4'))
        kernel = make_kernel(shape)
        expected = kernel.interpret(**values)[0]
        for backend in ('llvm', 'c'):
            for order in ('row-major', 'column-major'):
                for outline, group in ((True, ()), (False, (2, 2)), (True, (2, 2))):
                    schedule = Schedule(matrix_engine='sme', tile=(2 * self.lanes, 2 * self.lanes, 7),
                        pack_rhs=True, tile_order=order, outline_tiles=outline, tile_group=group)
                    exe = self.compiler.build(kernel, backend=backend, schedule=schedule)
                    np.testing.assert_array_equal(exe(**values)[0], expected)


if __name__ == '__main__': unittest.main()
