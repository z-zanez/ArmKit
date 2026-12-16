"""Normal-planner coverage and native accuracy for mixed precision and pow."""
import os
import platform
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor, select
from aks.auto_schedule import _default_schedule
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.runtime import Compiler
from test_auto_schedule import offline_compiler


def expression(x):
    wide = x.cast('f64')
    return select(x > 0, (wide * wide + 0.125).sqrt(), wide / 1.75).cast('f32')


def mixed_power(x, y):
    wide = x.cast('f64')
    return (wide * wide).cast('f32') + x ** y


class MixedPowSourceTests(unittest.TestCase):
    def test_planner_and_both_emitters(self):
        for bits in (128, 256, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            x = input_tensor('x', (3, 37))
            y = input_tensor('y', (1, 37))
            for graph in (Kernel('mixed', expression(x)), Kernel('power', x ** y)):
                for backend, emitter in (('c', VectorCEmitter), ('llvm', VectorLLVMEmitter)):
                    chosen = _default_schedule(graph, compiler=offline_compiler(), target=target,
                                               backend=backend, allow_host_queries=False)
                    self.assertEqual(chosen.matrix_engine, 'sve')
                    code = emitter().emit(lower_sve(graph, chosen, target))
                    self.assertIn('sv', code)
                    if graph.name == 'power':
                        self.assertIn('__aks_sve_powf', code)

    def test_pow_roundtrip_and_dtype(self):
        x = input_tensor('x', (7,))
        graph = Kernel('pow', (x ** 1.5, 2.0 ** x))
        self.assertEqual(Kernel.from_json(graph.to_json()).to_dict(), graph.to_dict())
        with self.assertRaises(TypeError):
            input_tensor('i', (7,), 'i32') ** 2


@unittest.skipUnless(platform.machine() == 'aarch64' and os.environ.get('AKS_TEST_ARTIFACTS'),
                     'requires scheduled Arm execution')
class NativeMixedPowTests(unittest.TestCase):
    def setUp(self):
        self.compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'mixed-pow-cache')
        self.target = Target.host()

    def build(self, graph, backend):
        schedule = _default_schedule(graph, compiler=self.compiler, target=self.target,
                                     backend=backend, allow_host_queries=False)
        self.assertEqual(schedule.matrix_engine, 'sve')
        return self.compiler.build(graph, backend=backend, schedule=schedule, target=self.target)

    def test_mixed_tails_layouts_and_rounding(self):
        rng = np.random.default_rng(57011)
        for shape in ((0,), (1,), (7,), (9,), (17,), (3, 37)):
            x = input_tensor('x', shape)
            graph = Kernel('mixed', expression(x))
            for backend in ('c', 'llvm'):
                candidate = self.build(graph, backend)
                scalar = self.compiler.build(graph, backend=backend, schedule=Schedule())
                data = rng.normal(size=(*shape[:-1], shape[-1] * 2)).astype('f4')[..., ::2]
                for values in (data, data[..., ::-1]):
                    want = scalar(x=values)[0]
                    got = candidate(x=values)[0]
                    np.testing.assert_array_equal(got.view('u4'), want.view('u4'))

    def test_pow_accuracy_specials_and_tail(self):
        rng = np.random.default_rng(73219)
        x = np.concatenate([np.exp2(rng.uniform(-149, 127, 100003)).astype('f4'),
            rng.uniform(.95, 1.05, 20003).astype('f4'),
            np.array([0, -0., -2, -2, -2, np.inf, -np.inf, np.nan, 1, 2, .5], 'f4')])
        y = np.concatenate([rng.uniform(-4, 4, 100003).astype('f4'),
            rng.uniform(-2000, 2000, 20003).astype('f4'),
            np.array([-1, -3, 3, 2, .5, 2, 3, 0, np.nan, np.inf, -np.inf], 'f4')])
        special = np.array([0, -0., -2, -1, -.5, .5, 1, 2, np.inf, -np.inf, np.nan,
                            np.nextafter(np.float32(0), np.float32(1))], 'f4')
        bases, exponents = np.meshgrid(special, special)
        x = np.concatenate([x, bases.ravel()])
        y = np.concatenate([y, exponents.ravel()])
        graph = Kernel('pow', input_tensor('x', x.shape) ** input_tensor('y', y.shape))
        with np.errstate(all='ignore'):
            want = np.power(x.astype('f8'), y.astype('f8')).astype('f4')
        for backend in ('c', 'llvm'):
            got = self.build(graph, backend)(x=x, y=y)[0]
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
            np.testing.assert_array_equal(np.isinf(got), np.isinf(want))
            known = ~np.isnan(want)
            np.testing.assert_array_equal(np.signbit(got[known]), np.signbit(want[known]))
            finite = np.isfinite(want)
            delta = np.abs(got[finite].view('u4').astype('i8') - want[finite].view('u4').astype('i8'))
            self.assertLessEqual(int(delta.max(initial=0)), 4)
            print('POW_MAX_ULP', backend, int(delta.max(initial=0)), flush=True)

    def test_normal_jit_export_and_prepared_replay(self):
        import tempfile
        from unittest.mock import patch
        from aks import jit, TensorType, OperatorBundle
        for backend in ('c', 'llvm'):
            with jit(mixed_power, compiler=self.compiler, target=self.target, backend=backend) as function:
                artifact = function.compile_artifact(TensorType((37,), 'f32'), TensorType((37,), 'f32'))
                self.assertEqual(artifact.schedule.matrix_engine, 'sve')
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'bundle'
                    artifact.executable.export(path)
                    self.assertTrue((path / 'licenses/sve-pow.LICENSE').is_file())
                    self.assertTrue((path / 'licenses/sve-pow.PROVENANCE').is_file())
                    with patch('subprocess.run', side_effect=AssertionError('export recompiled')):
                        binary = OperatorBundle(path).load()
                    x = np.linspace(.125, 4, 37, dtype='f4')
                    y = np.linspace(-2, 3, 37, dtype='f4')
                    arguments = {node.attr('name'): value for node, value in zip(binary.kernel.inputs, (x, y))}
                    call = binary.prepare(**arguments)
                    actual = call()[0].copy()
                    np.testing.assert_allclose(actual, x*x + np.power(x.astype('f8'), y).astype('f4'), rtol=5e-7)
                    np.testing.assert_array_equal(call()[0], actual)

    def test_mixed_specials_and_output_guards(self):
        from dataclasses import replace
        x = input_tensor('x', (3, 37))
        graph = Kernel('mixed_specials', expression(x))
        values = np.resize(np.array([0, -0., np.inf, -np.inf, np.nan, 1e-38, -1e-38, 1e20], 'f4'), (3, 37))
        for backend in ('c', 'llvm'):
            chosen = _default_schedule(graph, compiler=self.compiler, target=self.target, backend=backend)
            candidate = self.compiler.build(graph, backend=backend, target=self.target,
                                            schedule=replace(chosen, output_layout='strided'))
            baseline = self.compiler.build(graph, backend=backend, schedule=Schedule())
            storage = np.full((3, 77), 12345., dtype='f4')
            output = storage[:, 1:75:2][:, ::-1]
            want = baseline(x=values)[0]
            got = candidate(x=values, outputs=(output,))[0]
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
            finite = ~np.isnan(want)
            np.testing.assert_array_equal(got[finite].view('u4'), want[finite].view('u4'))
            np.testing.assert_array_equal(storage[:, ::2], 12345.)
            np.testing.assert_array_equal(storage[:, 75:], 12345.)


if __name__ == '__main__':
    unittest.main()
