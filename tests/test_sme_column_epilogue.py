"""Fused epilogues follow the ZA export axis without extra packed inputs."""
import os
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.sme_column_output import column_epilogue_views
from test_auto_schedule import TARGET
from test_output_layout import destination


def expression(m=17, k=19, n=33, kind='bias'):
    dot = input_tensor('a', (m, k)) @ input_tensor('b', (k, n))
    if kind == 'scalar':
        out = (dot + .25) * 2
    elif kind == 'bias':
        out = (dot + input_tensor('bias', (n,))) * .5
    elif kind == 'row':
        out = dot * input_tensor('scale', (m, 1))
    elif kind == 'residual':
        out = dot + input_tensor('residual', (m, n))
    elif kind == 'view':
        out = dot + input_tensor('view', (n, m)).T
    elif kind == 'slice':
        out = dot + input_tensor('view', (2*m, n))[::2, :]
    else:
        raise ValueError(kind)
    return Kernel('column_epilogue_'+kind, out)


class ColumnEpilogueTests(unittest.TestCase):
    def test_emitters_and_preparation_capacity(self):
        from aks.preparation import validate_preparations
        import llvmlite.binding as binding
        for kind in ('scalar', 'bias', 'row', 'residual', 'view', 'slice'):
            graph = expression(kind=kind)
            ordinary = lower_sme(graph, Schedule(matrix_engine='sme'), TARGET)
            strided = lower_sme(graph, Schedule(matrix_engine='sme', output_layout='strided'), TARGET)
            self.assertEqual(ordinary.workspace_bytes, strided.workspace_bytes)
            self.assertEqual(ordinary.preparations, strided.preparations)
            validate_preparations(strided)
            self.assertIn('svread_ver_za32_f32_m', ArmCEmitter().emit(strided))
            binding.parse_assembly(ArmLLVMEmitter().emit(strided)).verify()

    def test_complete_row_reductions_remain_horizontal(self):
        graph = expression()
        dot = next(node for node in graph.nodes if node.op == 'matmul')
        self.assertIsNone(column_epilogue_views(dot.sum(axis=1), dot))

    def test_bias_and_scalar_do_not_add_column_loads(self):
        def operations(body):
            return [ins.op for ins in body] + [op for ins in body for op in operations(ins.body)]
        for kind in ('scalar', 'bias'):
            program = lower_sme(expression(kind=kind), Schedule(matrix_engine='sme', output_layout='strided'), TARGET)
            self.assertNotIn('arm_source_words', operations(program.body))
        program = lower_sme(expression(kind='residual'), Schedule(matrix_engine='sme', output_layout='strided'), TARGET)
        self.assertIn('arm_source_words', operations(program.body))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeColumnEpilogueTests(unittest.TestCase):
    def test_fused_broadcast_views_guards_and_replay(self):
        from aks.runtime import Compiler
        compiler, rng = Compiler(), np.random.default_rng(607)
        cases = 0
        for backend in ('c', 'llvm'):
            for m, k, n in ((3, 7, 5), (17, 19, 33), (31, 0, 35), (0, 7, 19)):
                for kind in ('scalar', 'bias', 'row', 'residual', 'view', 'slice'):
                    graph = expression(m, k, n, kind)
                    exe = compiler.build(graph, backend=backend,
                        schedule=Schedule(matrix_engine='sme', output_layout='strided'))
                    for orientation in ('column', 'row', 'reverse'):
                        values = {}
                        for node in graph.inputs:
                            name = node.attr('name')
                            array = rng.normal(0, .2, node.shape).astype('f4')
                            if name not in ('a', 'b') and array.ndim == 2:
                                # For a transposed view, row-major source means column-major operand.
                                if (orientation == 'column') != (kind == 'view'):
                                    array = np.asfortranarray(array)
                                if orientation == 'reverse':
                                    array = array[::-1]
                            values[name] = array
                        expected_bits = None
                        for mode in ('plain', 'transpose', 'reverse', 'padded', 'column-reverse'):
                            storage, output, touched = destination((m, n), 'f4', 'transpose' if mode == 'column-reverse' else mode)
                            if mode == 'column-reverse':
                                output = output[:, ::-1]
                            call = exe.native(compiler).prepare(**values, outputs=(output,))
                            reference = graph.interpret(**values)[0]
                            call()
                            np.testing.assert_allclose(output, reference, rtol=5e-4, atol=5e-5)
                            np.testing.assert_array_equal(storage[~touched], 93)
                            if expected_bits is None:
                                expected_bits = output.copy().view('u4')
                            else:
                                np.testing.assert_array_equal(output.view('u4'), expected_bits)
                            output.fill(np.nan)
                            call()
                            np.testing.assert_array_equal(output.view('u4'), expected_bits)
                            cases += 1
        print('COLUMN_EPILOGUE_CASES', cases, flush=True)


if __name__ == '__main__':
    unittest.main()
