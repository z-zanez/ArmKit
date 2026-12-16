import os
import unittest

from aks import Kernel, Schedule, input_tensor, plan_composition
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from aks.sme_operand_fusion import computed_operand
from test_auto_schedule import TARGET, offline_compiler


class PowOperandTests(unittest.TestCase):
    def test_fuses_private_powers_without_reduction_or_public_output(self):
        left, right = input_tensor('left', (17, 19)), input_tensor('right', (19, 33))
        powered = left ** 1.5
        self.assertTrue(computed_operand(powered))
        self.assertFalse(computed_operand(left.sum(1, keepdims=True) ** 1.5))
        self.assertFalse(computed_operand(input_tensor('wide', (17, 19), 'f64') ** 1.5))
        compiler = offline_compiler()
        for outputs, expected in ((powered @ right, 1), ((powered @ right, powered), 2)):
            graph = Kernel('pow_ownership', outputs)
            plan = plan_composition(graph, compiler=compiler, target=TARGET, backend='llvm', workers=1)
            self.assertEqual(len(plan.stages), expected)

    def test_dynamic_and_constant_exponents_emit_through_both_backends(self):
        from llvmlite import binding
        for shape in ((17, 19, 33), (1, 1, 1), (0, 19, 33)):
            height, reduction, width = shape
            left, right = input_tensor('left', (height, reduction)), input_tensor('right', (reduction, width))
            for exponent in (.5, 1.5, 2., input_tensor('exponent', (reduction,))):
                graph = Kernel('pow_codegen', (left ** exponent) @ right)
                program = lower_sme(graph, Schedule(matrix_engine='sme', tile=(16, 64, 32)), TARGET)
                validate_preparations(program)
                ArmCEmitter().emit(program)
                binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    def test_half_power_requires_explicit_widening_and_keeps_existing_fusion_boundary(self):
        from aks.sme_operand_fusion import computed_half_operand
        for dtype in ('f16', 'bf16'):
            value = input_tensor('half', (17, 19), dtype)
            with self.assertRaisesRegex(TypeError, 'explicit FP32 or FP64'):
                value ** 1.5
            self.assertFalse(computed_half_operand((value.cast('f32') ** 1.5).cast(dtype)))


def source_power(left, right, exponent):
    return (left ** exponent) @ right


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled SME execution required')
class NativePowOperandTests(unittest.TestCase):
    def test_special_values_dynamic_exponents_replay_and_export(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        import numpy as np
        from aks import jit, load_function
        from aks.runtime import Compiler

        with tempfile.TemporaryDirectory() as directory:
            compiler = Compiler(cache_dir=Path(directory) / 'cache')
            for backend in ('c', 'llvm'):
                left = np.array([[0, -1, 2, np.inf, np.nan, 1e-20, -0.0],
                                 [1, -2, 3, 4, 5, 6, 7],
                                 [.25, .5, .75, 1, 1.25, 1.5, 1.75]], 'f4')[:, ::-1]
                right = np.arange(35, dtype='f4').reshape(7, 5) / 32 + .125
                exponent = np.array([.5, 1.5, 2, 0, -1, 1, 3], 'f4')
                with jit(source_power, backend=backend, compiler=compiler) as function:
                    with function.prepare(left, right, exponent) as prepared:
                        for iteration in range(2):
                            if iteration:
                                left[1:] *= .5
                            with np.errstate(all='ignore'):
                                expected = np.power(left.astype('f8'), exponent.astype('f8')) @ right.astype('f8')
                            np.testing.assert_allclose(prepared(), expected, rtol=8e-4, atol=8e-4, equal_nan=True)
                        destination = Path(directory) / (backend + '-export')
                        prepared.export(destination)
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('unexpected compile')):
                            with load_function(destination) as loaded:
                                np.testing.assert_allclose(loaded(left, right, exponent), expected,
                                                           rtol=8e-4, atol=8e-4, equal_nan=True)
