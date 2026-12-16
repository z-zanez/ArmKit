import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.sve_reduction import SVEReductionLowerer
from aks.transforms import common_subexpressions
from test_reduction_math_group import make_kernel
from test_sve_exp import instructions


class OutputMathGroupTests(unittest.TestCase):
    def test_output_groups_consume_without_new_workspace(self):
        for bits in (128, 256, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            for vectors in (2, 3, 4):
                width = vectors * bits // 32
                k = make_kernel((5, 2 * width + 1), 'softmax')
                p = lower_sve(k, Schedule(matrix_engine='sve', tile=(2, width, 1)), target)
                ops = list(instructions(p.body))
                self.assertEqual(sum(i.op == 'arm_fexpa' for i in ops), 2 * vectors + 2)
                self.assertEqual(sum(i.op == 'arm_store' for i in ops), 2 * vectors)
                with patch.object(SVEReductionLowerer, 'group_anchor', return_value=None):
                    control = lower_sve(k, Schedule(matrix_engine='sve', tile=(2, width, 1)), target)
                self.assertEqual(p.workspace_bytes, control.workspace_bytes)
                for emitter in (VectorCEmitter, VectorLLVMEmitter): emitter().emit(p)

    def test_small_non_exp_and_layout_consumers_keep_old_output(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        for n in (0, 1, 17, 65, 127, 129):
            x = input_tensor('x', (3, n))
            values = [x / (x*x).sum(1, keepdims=True), x.exp().T]
            if n < 128: values.append(make_kernel((3, n), 'softmax').outputs[0])
            for value in values:
                with patch.object(SVEReductionLowerer, 'grouped_output', side_effect=AssertionError('unexpected group')):
                    p = lower_sve(Kernel('unchanged_output', value),
                                  Schedule(matrix_engine='sve', tile=(1, 64, 1)), target)
                for emitter in (VectorCEmitter, VectorLLVMEmitter): emitter().emit(p)

    def test_multiple_outputs_and_nested_exp_emit_both_backends(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        x = input_tensor('x', (2, 3, 273))
        for expr in ((x * .1).exp() + (-x).exp(), (x.exp() * .01).exp()):
            p = lower_sve(Kernel('multi_output', (expr, x + 1)),
                          Schedule(matrix_engine='sve', tile=(4, 64, 1)), target)
            self.assertTrue(any(i.attrs.get('math_group') == 'exp-fast' for i in instructions(p.body)))
            for emitter in (VectorCEmitter, VectorLLVMEmitter): emitter().emit(p)

    def test_inverse_transposes_preserve_values_and_grouped_lowering(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        x = input_tensor('x', (2, 3, 273))
        exp = x.exp()
        kernel = Kernel('inverse_transposes',
                        (exp + exp.transpose(1, 0, 2).transpose(1, 0, 2), x + 1))
        direct = Kernel(kernel.name, (exp + exp, x + 1))
        canonical = common_subexpressions(kernel)
        self.assertFalse(any(n.op == 'transpose' for n in canonical.nodes))
        self.assertEqual(sum(n.op == 'exp' for n in canonical.nodes), 1)
        values = np.linspace(-3, 3, np.prod(x.shape), dtype='f4').reshape(x.shape)
        for array in (values, values[:, :, ::-1]):
            for expected, actual in zip(kernel.interpret(x=array), canonical.interpret(x=array)):
                np.testing.assert_array_equal(actual, expected)
        schedule = Schedule(matrix_engine='sve', tile=(4, 64, 1))
        program = lower_sve(kernel, schedule, target)
        control = lower_sve(direct, schedule, target)
        self.assertTrue(any(i.attrs.get('math_group') == 'exp-fast' for i in instructions(program.body)))
        self.assertEqual(program.workspace_bytes, control.workspace_bytes)
        for emitter in (VectorCEmitter, VectorLLVMEmitter):
            self.assertEqual(emitter().emit(program), emitter().emit(control))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated SVE machine')
class NativeOutputMathGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile
        from pathlib import Path
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'output-math-group'
        cls.compiler = Compiler(cache_dir=cls.root / 'kernels')
        cls.target = Target.host()
        cls.lanes = cls.target.sve_bits // 32

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def build(self, k, backend, vectors=4, rows=1):
        return self.compiler.build(k, backend=backend, target=self.target,
            schedule=Schedule(matrix_engine='sve', tile=(rows, vectors * self.lanes, 1), workspace_reuse=True))

    def test_normalization_group_boundaries_and_strides(self):
        for backend in ('llvm', 'c'):
            for vectors in (2, 3, 4):
                for extra in (0, 1, self.lanes - 1):
                    n = 2 * vectors * self.lanes + extra
                    values = np.random.default_rng(n).uniform(-100, 5, (5, n)).astype('f4')[:, ::-1]
                    k = make_kernel(values.shape, 'softmax')
                    z = values.astype('f8') - values.max(1, keepdims=True)
                    expected = np.exp(z) / np.exp(z).sum(1, keepdims=True)
                    exe = self.build(k, backend, vectors, rows=2)
                    np.testing.assert_allclose(exe(x=values)[0], expected, rtol=4e-6, atol=1e-7)

    def test_special_values_and_nested_multioutput(self):
        shape = (2, 3, 2 * 4 * self.lanes + 3)
        x = input_tensor('x', shape)
        for backend in ('llvm', 'c'):
            for j, expr in enumerate((x.exp(), (x.exp() * .01).exp(), x.exp() + (-x).exp())):
                k = Kernel('output_nested_' + str(j), (expr, x + 1))
                exe = self.build(k, backend, rows=4)
                values = np.linspace(-3, 3, np.prod(shape), dtype='f4').reshape(shape)
                for special in (-104, -90, -87, 87, 88.5, 89, np.inf, -np.inf, np.nan):
                    values[:, :, ::31] = special
                    with np.errstate(over='ignore', invalid='ignore'):
                        expected = k.interpret(x=values)
                        actual = exe(x=values)
                    for result, reference in zip(actual, expected):
                        np.testing.assert_allclose(result, reference, rtol=6e-6, atol=3e-6)

    def test_grouped_output_guards_aot_and_parallel(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool

        shape = (7, 8 * self.lanes + 3)
        k = make_kernel(shape, 'softmax')
        values = np.linspace(-100, 3, np.prod(shape), dtype='f4').reshape(shape)
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                exe = self.build(k, backend, rows=2)
                expected = k.interpret(x=values)[0]
                out = np.full(values.size + 32, 12345, 'f4')
                work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                actual = exe(x=values, outputs=(out[16:-16].reshape(shape),), workspace=work[64:-64])[0]
                np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=1e-7)
                for guard in (out[:16], out[-16:]): np.testing.assert_array_equal(guard, 12345)
                for guard in (work[:64], work[-64:]): np.testing.assert_array_equal(guard, 165)
                bundle = export_bundle(exe, self.root / ('aot-' + backend))
                with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT compiled')):
                    loaded = OperatorBundle(bundle).load()
                    np.testing.assert_allclose(loaded(x=values)[0], expected, rtol=4e-6, atol=1e-7)
                parallel = self.compiler.build(k, backend=backend, target=self.target, pool=pool,
                    schedule=Schedule(matrix_engine='sve', tile=(2, 4 * self.lanes, 1), threads=2, task_rows=2))
                np.testing.assert_allclose(parallel(x=values)[0], expected, rtol=4e-6, atol=1e-7)
                changed = values[:, ::-1].copy()
                wanted = k.interpret(x=changed)[0]
                np.testing.assert_allclose(loaded(x=changed)[0], wanted, rtol=4e-6, atol=1e-7)
                np.testing.assert_allclose(parallel(x=changed)[0], wanted, rtol=4e-6, atol=1e-7)


if __name__ == '__main__': unittest.main()
