import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.sve_reduction import SVEReductionLowerer
from test_sve_exp import instructions


def make_kernel(shape, kind='sum'):
    x = input_tensor('x', shape)
    if kind == 'sum': return Kernel('group_sum', x.exp().sum(-1, order='reassociated'))
    z = x - x.max(-1, keepdims=True)
    e = z.exp()
    total = e.sum(-1, keepdims=True, order='reassociated')
    return Kernel('group_' + kind, e / total if kind == 'softmax' else z - total.log())


class ReductionMathGroupTests(unittest.TestCase):
    def test_group_results_remain_in_registers(self):
        for bits in (128, 256, 512, 2048):
            lanes = bits // 32
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            for vectors in (2, 3, 4):
                for kind in ('sum', 'softmax', 'logsoftmax'):
                    p = lower_sve(make_kernel((3, 2 * vectors * lanes + 1), kind),
                                  Schedule(matrix_engine='sve', tile=(1, vectors * lanes, 1)), target)
                    groups = [i for i in instructions(p.body) if i.op == 'reduce_group']
                    self.assertTrue(groups)
                    self.assertTrue(all(len(i.attrs['results']) == len(i.attrs['accs'])
                                        for i in groups))
                    self.assertGreater(sum(i.op == 'arm_fexpa' for i in instructions(p.body)), 0)
                    for emitter in (VectorCEmitter, VectorLLVMEmitter): emitter().emit(p)

    def test_strict_small_and_non_exp_sources_unchanged(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        for n in (0, 1, 17, 63, 64, 65, 127, 129):
            x = input_tensor('x', (3, n))
            outputs = [x.sum(1, order='reassociated'), x.exp().sum(1)]
            if n < 128: outputs.append(x.exp().sum(1, order='reassociated'))
            for expr in outputs:
                k = Kernel('no_group', expr)
                s = Schedule(matrix_engine='sve', tile=(1, 64, 1))
                p = lower_sve(k, s, target)
                with patch.object(SVEReductionLowerer, 'group_anchor', return_value=None):
                    control = lower_sve(k, s, target)
                for emitter in (VectorCEmitter, VectorLLVMEmitter):
                    emitter().emit(p)
                    emitter().emit(control)
                self.assertEqual(p.workspace_bytes, control.workspace_bytes)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated SVE machine')
class NativeReductionMathGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile
        from pathlib import Path
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'reduction-math-group'
        cls.compiler = Compiler(cache_dir=cls.root / 'kernels')
        cls.target = Target.host()
        cls.lanes = cls.target.sve_bits // 32

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def build(self, kernel, backend, width=4, **kwargs):
        return self.compiler.build(kernel, backend=backend, target=self.target,
            schedule=Schedule(matrix_engine='sve', tile=(1, width * self.lanes, 1), **kwargs))

    def test_normalization_against_float64(self):
        for backend in ('llvm', 'c'):
            for n in (1, 17, 63, 64, 65, 193, 1025):
                values = np.random.default_rng(n).uniform(-95, 5, (3, n)).astype('f4')[:, ::-1]
                z = values.astype('f8') - values.max(1, keepdims=True)
                total = np.exp(z).sum(1, keepdims=True)
                for kind in ('softmax', 'logsoftmax'):
                    exe = self.build(make_kernel(values.shape, kind), backend, workspace_reuse=True)
                    expected = np.exp(z) / total if kind == 'softmax' else z - np.log(total)
                    actual = exe(x=values)[0]
                    np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=3e-6)

    def test_special_values_fusion_and_axes(self):
        for backend in ('llvm', 'c'):
            for width in (2, 3, 4):
                n = width * self.lanes + 1
                shape = (2, n, 3)
                x = input_tensor('x', shape)
                expressions = [x.exp(), x.exp() * .25 + x, (x.exp() * .01).exp(), x.exp() + (-x).exp()]
                for j, expr in enumerate(expressions):
                    k = Kernel('axis_fused_' + str(j), expr.sum(1, order='reassociated'))
                    values = np.linspace(-3, 3, np.prod(shape), dtype='f4').reshape(shape)[:, ::-1, :]
                    np.testing.assert_allclose(self.build(k, backend, width)(x=values)[0],
                        k.interpret(x=values)[0], rtol=5e-6, atol=2e-5)
            n = 4 * self.lanes + 1
            kernel = make_kernel((2, n))
            exe = self.build(kernel, backend)
            for i in range(4 * self.lanes):
                values = np.full((2, n), -90, 'f4')
                values[0, i] = (-104, -87, 87, 88.5, 89, np.inf, -np.inf, np.nan)[i % 8]
                expected = np.exp(values.astype('f8')).sum(1).astype('f4')
                np.testing.assert_allclose(exe(x=values)[0], expected, rtol=4e-6, atol=0)

    def test_nested_layout_does_not_reuse_wrong_coordinates(self):
        n = 4 * self.lanes
        x = input_tensor('x', (n, n))
        a = x.exp()
        expr = a + (a.T * .01).exp()
        kernel = Kernel('nested_layout', expr.sum(1, order='reassociated'))
        values = np.random.default_rng(5).uniform(-2, 2, (n, n)).astype('f4')
        for backend in ('llvm', 'c'):
            np.testing.assert_allclose(self.build(kernel, backend)(x=values)[0],
                kernel.interpret(x=values)[0], rtol=5e-6, atol=1e-5)

    def test_guards_aot_and_parallel(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        shape = (7, 4 * self.lanes + 3)
        k = make_kernel(shape, 'softmax')
        values = np.linspace(-100, 3, np.prod(shape), dtype='f4').reshape(shape)
        expected = k.interpret(x=values)[0]
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                exe = self.build(k, backend, workspace_reuse=True)
                out = np.full(values.size + 32, 12345, 'f4')
                work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                actual = exe(x=values, outputs=(out[16:-16].reshape(shape),), workspace=work[64:-64])[0]
                np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=1e-7)
                np.testing.assert_array_equal(out[:16], 12345)
                np.testing.assert_array_equal(out[-16:], 12345)
                np.testing.assert_array_equal(work[:64], 165)
                np.testing.assert_array_equal(work[-64:], 165)
                bundle = export_bundle(exe, self.root / ('aot-' + backend))
                with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT compiled')):
                    np.testing.assert_allclose(OperatorBundle(bundle).load()(x=values)[0], expected, rtol=4e-6, atol=1e-7)
                parallel = self.compiler.build(k, backend=backend, target=self.target, pool=pool,
                    schedule=Schedule(matrix_engine='sve', tile=(1, 4 * self.lanes, 1), threads=2, task_rows=2))
                np.testing.assert_allclose(parallel(x=values)[0], expected, rtol=4e-6, atol=1e-7)


if __name__ == '__main__': unittest.main()
