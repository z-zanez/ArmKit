from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from aks.sme_outline import stream_regions
from tests.test_fp32_grid import make_kernel, target
import tests.test_fp32_grid as grid_tests
from tests.test_scan import instructions


class FP32PipelineTests(unittest.TestCase):
    def test_emission_and_workspace(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for k in (0, 1, 2, 4, 5, 35):
                for unroll in (1, 4):
                    base = Schedule(matrix_engine='sme', tile=(2 * lanes, 2 * lanes, 7),
                                    reduction_unroll=unroll, output_layout='strided')
                    for options in ({}, {'outline_tiles': True},
                                    {'pack_rhs': True, 'tile_group': (2, 2)},
                                    {'tile_order': 'column-major', 'za_pack': True,
                                     'streaming_packing': True}):
                        schedule = replace(base, **options)
                        kernel = make_kernel((17, 19, k), True)
                        original = lower_sme(kernel, schedule, target(bits))
                        changed = lower_sme(kernel, replace(schedule, k_pipeline=True), target(bits))
                        self.assertEqual(changed.workspace_bytes, original.workspace_bytes)
                        validate_preparations(changed)
                        stream_regions(changed)
                        loops = [i for i in instructions(changed.body) if i.op == 'reduce_group']
                        self.assertEqual(bool(loops), k > unroll)
                        if not k:
                            self.assertFalse(any(i.op == 'arm_mopa' for i in instructions(changed.body)))
                        for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(changed)

    def test_single_lane_grid_and_row_outputs_use_pipeline(self):
        product = input_tensor('a', (17, 35)) @ input_tensor('b', (35, 19))
        schedule = Schedule(matrix_engine='sme', tile=(16, 32, 7), k_pipeline=True)
        for kernel in (Kernel('plain_pipeline', product),
                       Kernel('row_pipeline', (product, product.sum(axis=1)))):
            program = lower_sme(kernel, schedule, target())
            self.assertTrue(any(i.op == 'reduce_group' for i in instructions(program.body)))
            for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(program)

    def test_padded_work_and_horizontal_export_profile(self):
        from aks.work_profile import _compute_work
        schedule = Schedule(matrix_engine='sme', tile=(16, 64, 7), k_pipeline=True,
                            output_layout='strided')
        work = _compute_work(make_kernel((17, 19, 35)), schedule, target())
        self.assertEqual(work['sme_outer_products'], 2 * 4 * 35)
        self.assertEqual(work['za_row_exports'], 17 * 2)
        self.assertEqual(work['output_vector_stores'], 17 * 2)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME')
class NativeFP32PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        grid_tests.NativeFP32GridTests.setUpClass.__func__(cls)
        cls.root = cls.root / 'pipeline'
        cls.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_order_guards_mutation_and_row_epilogues(self):
        rng = np.random.default_rng(616)
        for shape in ((1, 1, 1), (17, 19, 0), (17, 19, 2), (33, 19, 5), (35, 19, 35)):
            m, n, k = shape
            values = dict(a=rng.normal(size=(m, k)).astype('f4').T.copy().T[:, ::-1],
                          b=rng.normal(size=(k, n)).astype('f4')[:, ::-1],
                          bias=rng.normal(size=n).astype('f4'),
                          row_bias=rng.normal(size=(m, 1)).astype('f4'))
            base_kernel = make_kernel(shape, True)
            kernel = Kernel('pipeline_rows', (base_kernel.outputs[0], base_kernel.outputs[0].sum(axis=1)))
            for backend in ('c', 'llvm'):
                base = Schedule(matrix_engine='sme', tile=(2*self.lanes, 2*self.lanes, 7))
                ordinary = self.compiler.build(kernel, backend=backend, schedule=base)
                for unroll in (1, 4):
                    schedule = replace(base, k_pipeline=True, reduction_unroll=unroll,
                        pack_rhs=unroll == 4, outline_tiles=unroll == 4,
                        tile_order='column-major' if unroll == 4 else 'row-major')
                    exe = self.compiler.build(kernel, backend=backend, schedule=schedule)
                    guard = np.full(exe.workspace_bytes + 128, 165, 'u1')
                    owners = [np.full(np.prod(o.shape)+32, 12345, 'f4') for o in kernel.outputs]
                    outputs = tuple(a[16:-16].reshape(o.shape) for a, o in zip(owners, kernel.outputs))
                    call = exe.prepare(**values, outputs=outputs, workspace=guard[64:-64])
                    for _ in range(2):
                        original = tuple(a.copy() for a in ordinary(**values))
                        expected = kernel.interpret(**values)
                        before = {name: a.tobytes() for name, a in values.items()}
                        for output in outputs: output.fill(np.nan)
                        call()
                        for actual, exact, reference in zip(outputs, original, expected):
                            np.testing.assert_array_equal(actual.view('u4'), exact.view('u4'))
                            np.testing.assert_allclose(actual, reference, rtol=2e-4, atol=2e-4)
                        self.assertEqual(before, {name: a.tobytes() for name, a in values.items()})
                        for owner in owners:
                            np.testing.assert_array_equal(owner[:16], 12345)
                            np.testing.assert_array_equal(owner[-16:], 12345)
                        np.testing.assert_array_equal(guard[:64], 165)
                        np.testing.assert_array_equal(guard[-64:], 165)
                        values['a'] *= .5

    def test_parallel_shared_packing_and_aot(self):
        build = self.compiler.build
        def pipelined(*args, **kwargs):
            kwargs['schedule'] = replace(kwargs['schedule'], k_pipeline=True)
            return build(*args, **kwargs)
        with patch.object(self.compiler, 'build', side_effect=pipelined):
            grid_tests.NativeFP32GridTests.test_parallel_shared_packing_and_aot_replay(self)


if __name__ == '__main__': unittest.main()
