"""Contiguous column exports preserve the original FP32 SME accumulation."""
import os
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from test_auto_schedule import TARGET
from test_output_layout import destination


def kernel(m, k, n):
    return Kernel('vertical_output', input_tensor('a', (m, k)) @ input_tensor('b', (k, n)))


class VerticalOutputTests(unittest.TestCase):
    def test_both_emitters_keep_horizontal_fallback_and_vertical_predicates(self):
        graph = kernel(17, 19, 33)
        schedule = Schedule(matrix_engine='sme', output_layout='strided')
        program = lower_sme(graph, schedule, TARGET)
        c = ArmCEmitter().emit(program)
        llvm = ArmLLVMEmitter().emit(program)
        self.assertIn('svread_ver_za32_f32_m', c)
        self.assertIn('svread_hor_za32_f32_m', c)
        self.assertIn('llvm.aarch64.sme.read.vert.nxv4f32', llvm)
        self.assertEqual(program.stride_count, 6)
        import llvmlite.binding as binding
        binding.parse_assembly(llvm).verify()

    def test_contiguous_paths_do_not_get_vertical_exports(self):
        graph = kernel(17, 19, 33)
        for graph in (graph, Kernel('fused', graph.outputs[0]+1)):
            self.assertNotIn('svread_ver_za32_f32_m', ArmCEmitter().emit(lower_sme(graph, Schedule(matrix_engine='sme'), TARGET)))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeVerticalOutputTests(unittest.TestCase):
    def test_tail_empty_stride_and_bitwise_layout_replay(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        rng = np.random.default_rng(813)
        for backend in ('c', 'llvm'):
            for m, k, n in ((1, 7, 1), (3, 7, 5), (17, 19, 33), (31, 0, 35), (0, 7, 19), (33, 65, 67)):
                graph = kernel(m, k, n)
                values = dict(a=rng.normal(size=(m, k)).astype('f4')[:, ::-1],
                              b=rng.normal(size=(k, n)).astype('f4')[::-1, :])
                reference = values['a'].astype('f8') @ values['b'].astype('f8')
                for width in (16, 32, 64):
                    exe = compiler.build(graph, backend=backend,
                        schedule=Schedule(matrix_engine='sme', tile=(16, width, 32), output_layout='strided'))
                    expected = None
                    for mode in ('plain', 'transpose', 'reverse', 'padded', 'column-reverse'):
                        storage, output, touched = destination((m, n), 'f4', 'transpose' if mode == 'column-reverse' else mode)
                        if mode == 'column-reverse': output = output[:, ::-1]
                        call = exe.native(compiler).prepare(**values, outputs=(output,))
                        call()
                        np.testing.assert_allclose(output, reference, rtol=5e-4, atol=5e-5)
                        np.testing.assert_array_equal(storage[~touched], 93)
                        if expected is None: expected = output.copy()
                        else: np.testing.assert_array_equal(output.view('u4'), expected.view('u4'))
                        output.fill(np.nan)
                        call()
                        np.testing.assert_array_equal(output.view('u4'), expected.view('u4'))


if __name__ == '__main__':
    unittest.main()
