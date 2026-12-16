import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, kernel, nn
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from test_ordering_llvm import execute_host


@kernel
def normalized_selection(x):
    values, indices = x.topk(3)
    return nn.softmax(values), indices


def reference_norm(x, weight, bias, ndim, eps, rms=False):
    x = x.astype('f8')
    axes = tuple(range(x.ndim-ndim, x.ndim))
    mean = np.zeros(tuple(1 if i in axes else s for i, s in enumerate(x.shape))) if rms else x.mean(axes, keepdims=True)
    centered = x - mean
    inv = 1 / np.sqrt((centered * centered).mean(axes, keepdims=True) + eps)
    return (centered * inv * weight + bias), mean, inv


class NormalizationTests(unittest.TestCase):
    def test_forward_types_axes_stats_and_symbolic_batch(self):
        rng = np.random.default_rng(1901)
        for dtype in ('f16', 'bf16', 'f32', 'f64'):
            from aks import DType
            values = rng.normal(size=(2, 3, 5)).astype(DType(dtype).numpy_name)
            for ndim in (1, 2, 3):
                x = input_tensor('x', values.shape, dtype)
                for rms in (False, True):
                    forward = nn.rms_norm(x, normalized_ndim=ndim) if rms else nn.layer_norm(x, normalized_ndim=ndim)
                    actual = Kernel('norm', forward).interpret(x=values)
                    y, mean, inv = reference_norm(values, 1, 0, ndim, 1e-5, rms)
                    expected = (y, inv) if rms else (y, mean, inv)
                    self.assertEqual(forward[0].dtype, x.dtype)
                    self.assertEqual(forward[-1].dtype, x.dtype.accumulator)
                    for i, (a, e) in enumerate(zip(actual, expected)):
                        np.testing.assert_allclose(a.astype('f8'), e, rtol=.008 if i == 0 and dtype in ('f16', 'bf16') else 3e-6, atol=3e-6)
            x = input_tensor('x', ('B', 3, 5), dtype)
            graph = Kernel('symbolic_norm', nn.layer_norm(x, normalized_ndim=2))
            self.assertEqual(graph.bind({'x': values}).outputs[1].shape, (2, 1, 1))
            self.assertEqual(Kernel.from_json(graph.to_json()).digest, graph.digest)

    def test_softmax_logsoftmax_and_backward_numerical_derivatives(self):
        rng = np.random.default_rng(71)
        for shape, axis in (((3, 5), 1), ((3, 5), 0), ((2, 3, 5), -2)):
            values = rng.normal(size=shape)
            grad = rng.normal(size=shape)
            x, g = input_tensor('x', shape, 'f64'), input_tensor('g', shape, 'f64')
            for log in (False, True):
                y = nn.log_softmax(x, axis) if log else nn.softmax(x, axis)
                dx = nn.log_softmax_backward(y, g, axis) if log else nn.softmax_backward(y, g, axis)
                actual, derivative = Kernel('softmax', (y, dx)).interpret(x=values, g=grad)
                def loss(v):
                    z = v - v.max(axis, keepdims=True)
                    normalizer = np.exp(z).sum(axis, keepdims=True)
                    return np.sum(grad * (z - np.log(normalizer) if log else np.exp(z) / normalizer))
                z = values - values.max(axis, keepdims=True)
                expected = z - np.log(np.exp(z).sum(axis, keepdims=True)) if log else np.exp(z) / np.exp(z).sum(axis, keepdims=True)
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
                for coordinate in np.ndindex(shape):
                    plus, minus = values.copy(), values.copy()
                    plus[coordinate] += 1e-6
                    minus[coordinate] -= 1e-6
                    self.assertAlmostEqual(derivative[coordinate], (loss(plus)-loss(minus))/2e-6, delta=2e-8)

    def test_layer_rms_input_and_parameter_gradients_finite_difference(self):
        rng = np.random.default_rng(96)
        for shape, ndim in (((2, 3), 1), ((2, 2, 3), 2), ((2, 3), 2)):
            values, grad = rng.normal(size=shape), rng.normal(size=shape)
            parameter_shape = shape[-ndim:]
            weight, bias = rng.normal(size=parameter_shape), rng.normal(size=parameter_shape)
            x, g = input_tensor('x', shape, 'f64'), input_tensor('g', shape, 'f64')
            w, b = input_tensor('w', parameter_shape, 'f64'), input_tensor('b', parameter_shape, 'f64')
            for rms in (False, True):
                if rms:
                    y, inv = nn.rms_norm(x, w, normalized_ndim=ndim, eps=.01)
                    gradients = nn.rms_norm_backward(x, g, inv, w, normalized_ndim=ndim)
                    bindings = dict(x=values, g=grad, w=weight)
                else:
                    y, mean, inv = nn.layer_norm(x, w, b, normalized_ndim=ndim, eps=.01)
                    gradients = nn.layer_norm_backward(x, g, mean, inv, w, normalized_ndim=ndim)
                    bindings = dict(x=values, g=grad, w=weight, b=bias)
                result = Kernel('derivatives', (y, *gradients)).interpret(**bindings)
                for role, derivative in zip(('x', 'w', 'b'), result[1:]):
                    for coordinate in np.ndindex(bindings[role].shape):
                        def loss(sign):
                            inputs = {name: a.copy() for name, a in bindings.items()}
                            inputs[role][coordinate] += sign * 1e-6
                            y, _, _ = reference_norm(inputs['x'], inputs['w'], inputs.get('b', 0), ndim, .01, rms)
                            return np.sum(y * grad)
                        self.assertAlmostEqual(derivative[coordinate], (loss(1)-loss(-1))/2e-6, delta=2e-8)

    def test_frontend_composition_roundtrip_and_empty_batch(self):
        x = input_tensor('x', (3, 17))
        graph = normalized_selection.trace(x)
        self.assertTrue(graph.has_sources)
        self.assertFalse(any(n.op in nn.__all__ for n in graph.nodes))
        values = np.arange(51, dtype='f4').reshape(3, 17)
        probabilities, indices = graph.interpret(x=values)
        np.testing.assert_array_equal(indices, np.array([[16, 15, 14]]*3))
        np.testing.assert_allclose(probabilities.sum(1), 1, atol=1e-6)
        self.assertEqual(Kernel.from_json(graph.to_json()).digest, graph.digest)
        x, g = input_tensor('x', (0, 5)), input_tensor('g', (0, 5))
        _, mean, inv = nn.layer_norm(x)
        result = Kernel('empty', nn.layer_norm_backward(x, g, mean, inv)).interpret(x=np.empty((0, 5), 'f4'), g=np.empty((0, 5), 'f4'))
        self.assertEqual(result[0].shape, (0, 5))
        np.testing.assert_array_equal(result[1], np.zeros(5))
        np.testing.assert_array_equal(result[2], np.zeros(5))

    def test_validation_and_no_opaque_lowering(self):
        x, g = input_tensor('x', (3, 5)), input_tensor('g', (3, 5))
        for bad in (input_tensor('x', (3, 5), 'i32'), 3):
            with self.assertRaises(TypeError): nn.softmax(bad)
        for axis in (True, 2, -3):
            with self.assertRaises(ValueError): nn.softmax(x, axis)
        for ndim in (True, 0, 3):
            with self.assertRaises(ValueError): nn.layer_norm(x, normalized_ndim=ndim)
        for eps in (0, -1, float('inf'), float('nan'), True, 1e-100):
            with self.assertRaises(ValueError): nn.rms_norm(x, eps=eps)
        with self.assertRaises(ValueError): nn.layer_norm(input_tensor('x', (3, 'N')))
        with self.assertRaises(ValueError): nn.layer_norm(x, input_tensor('w', (3,)))
        with self.assertRaises(TypeError): nn.layer_norm(x, input_tensor('w', (5,), 'f64'))
        with self.assertRaises(ValueError): nn.softmax_backward(x, input_tensor('g', (3, 5), 'f64'))
        with self.assertRaises(ValueError): nn.layer_norm_backward(x, g, x, x)
        outputs = nn.layer_norm(x)
        graph = Kernel('training', (*outputs, *nn.layer_norm_backward(x, g, outputs[1], outputs[2])))
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        scalar = lower(graph, Schedule(workspace_reuse=True))
        sve = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True), target)
        for program, emitters in ((scalar, (CEmitter, LLVMEmitter)), (sve, (VectorCEmitter, VectorLLVMEmitter))):
            for emitter in emitters:
                text = emitter().emit(program)
                self.assertNotIn('cblas', text)

    def test_softmax_half_precision_and_special_value_policy(self):
        from aks import DType
        for dtype in ('f16', 'bf16', 'f32', 'f64'):
            values = np.array([[80, 79, -80], [-80, -81, -82]], dtype=DType(dtype).numpy_name)
            x = input_tensor('x', values.shape, dtype)
            for log in (False, True):
                expression = nn.log_softmax(x) if log else nn.softmax(x)
                result = Kernel('softmax_types', expression).interpret(x=values)[0]
                z = values.astype('f8') - values.astype('f8').max(1, keepdims=True)
                expected = z - np.log(np.exp(z).sum(1, keepdims=True)) if log else np.exp(z) / np.exp(z).sum(1, keepdims=True)
                np.testing.assert_allclose(result.astype('f8'), expected, rtol=.008, atol=1e-7)
                self.assertEqual(expression.dtype, x.dtype)
        values = np.array([[np.nan, 1, 2], [np.inf, 1, 2], [-np.inf]*3], 'f4')
        x = input_tensor('x', values.shape)
        with np.errstate(invalid='ignore', divide='ignore'):
            for output in Kernel('special', (nn.softmax(x), nn.log_softmax(x))).interpret(x=values):
                self.assertTrue(np.isnan(output).all())


@unittest.skipUnless(importlib.util.find_spec('llvmlite'), 'optional LLVM verifier not installed')
class NormalizationLLVMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from llvmlite import binding as llvm
        cls.llvm = llvm
        llvm.initialize_all_targets()
        llvm.initialize_all_asmprinters()

    def test_host_training_graphs_and_sve_objects(self):
        for ndim in (1, 2):
            shape = (2, 3, 5)
            x, g = input_tensor('x', shape), input_tensor('g', shape)
            values = np.random.default_rng(84).normal(size=shape).astype('f4')
            gradient = np.random.default_rng(18).normal(size=shape).astype('f4')
            for rms in (False, True):
                if rms:
                    forward = nn.rms_norm(x, normalized_ndim=ndim)
                    backward = nn.rms_norm_backward(x, g, forward[1], normalized_ndim=ndim)
                else:
                    forward = nn.layer_norm(x, normalized_ndim=ndim)
                    backward = nn.layer_norm_backward(x, g, forward[1], forward[2], normalized_ndim=ndim)
                graph = Kernel('training', (*forward, *backward))
                for array in (values, values[..., ::-1]):
                    expected = graph.interpret(x=array, g=gradient)
                    actual = execute_host(self.llvm, graph, {'x': array, 'g': gradient}, expected)
                    for a, e in zip(actual, expected): np.testing.assert_allclose(a, e, rtol=5e-6, atol=3e-6)
                for bits in (128, 384, 512):
                    target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
                    p = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, bits // 32, 1), workspace_reuse=True), target)
                    module = self.llvm.parse_assembly(VectorLLVMEmitter().emit(p))
                    module.verify()
                    machine = self.llvm.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
                    module.triple = 'aarch64-linux-gnu'
                    module.data_layout = str(machine.target_data)
                    self.assertTrue(machine.emit_object(module).startswith(b'\x7fELF'))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm normalization job required')
class NativeNormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'normalization'
        cls.compiler = Compiler(cache_dir=cls.root / 'kernels')
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_native_forward_backward_types_layouts_and_stats(self):
        from aks import DType
        for dtype in ('f16', 'bf16', 'f32', 'f64'):
            values = np.random.default_rng(59).normal(size=(3, 17)).astype(DType(dtype).numpy_name)
            gradient = np.random.default_rng(41).normal(size=(3, 17)).astype(DType(dtype).numpy_name)
            x, g = input_tensor('x', values.shape, dtype), input_tensor('g', values.shape, dtype)
            for rms in (False, True):
                if rms:
                    forward = nn.rms_norm(x)
                    backward = nn.rms_norm_backward(x, g, forward[1])
                else:
                    forward = nn.layer_norm(x)
                    backward = nn.layer_norm_backward(x, g, forward[1], forward[2])
                graph = Kernel('norm_training', (*forward, *backward))
                for backend in ('c', 'llvm'):
                    for engine in ('scalar', 'sve') if dtype != 'f64' else ('scalar',):
                        schedule = Schedule(workspace_reuse=True) if engine == 'scalar' else Schedule(
                            matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1), workspace_reuse=True)
                        exe = self.compiler.build(graph, schedule=schedule, backend=backend)
                        scratch = np.full(exe.workspace_bytes + 128, 165, 'u1')
                        for a in (values, values[:, ::-1], np.broadcast_to(values[1], values.shape)):
                            wanted = graph.interpret(x=a, g=gradient)
                            actual = exe(x=a, g=gradient, workspace=scratch[64:-64])
                            for out, ref in zip(actual, wanted):
                                np.testing.assert_allclose(out.astype('f8'), ref.astype('f8'),
                                    rtol=.01 if dtype in ('f16', 'bf16') else 8e-6, atol=3e-5)
                            np.testing.assert_array_equal(scratch[:64], 165)
                            np.testing.assert_array_equal(scratch[-64:], 165)

    def test_native_softmax_specials_and_parallel_aot(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        from unittest.mock import patch
        values = np.random.default_rng(76).normal(size=(7, 19)).astype('f4')
        gradient = np.random.default_rng(46).normal(size=values.shape).astype('f4')
        x, g = input_tensor('x', values.shape), input_tensor('g', values.shape)
        for backend in ('llvm', 'c'):
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
                for log in (False, True):
                    values[:] = np.random.default_rng(76).normal(size=values.shape)
                    y = nn.log_softmax(x) if log else nn.softmax(x)
                    dx = nn.log_softmax_backward(y, g) if log else nn.softmax_backward(y, g)
                    graph = Kernel('softmax_training', (y, dx))
                    schedule = Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1),
                                        threads=2, task_rows=3, workspace_reuse=True)
                    exe = self.compiler.build(graph, schedule=schedule, backend=backend, pool=pool)
                    bundle = export_bundle(exe, self.root / f'{backend}-softmax-{log}')
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('no AOT compilation')):
                        loaded = OperatorBundle(bundle).load(pool=pool)
                        call = loaded.prepare_launch(x=values, g=gradient)
                        for special in (False, True):
                            if special:
                                values[0, 0], values[1, 0], values[2, :] = np.nan, np.inf, -np.inf
                            with np.errstate(invalid='ignore', divide='ignore'):
                                expected = graph.interpret(x=values, g=gradient)
                                actual = call()
                            for out, ref in zip(actual, expected):
                                np.testing.assert_allclose(out, ref, rtol=8e-6, atol=8e-6, equal_nan=True)

    def test_native_multidimensional_affine_and_input_gradient_partition(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        arrays = {name: np.random.default_rng(seed).normal(size=shape).astype('f4')
                  for name, shape, seed in (('x', (3, 2, 5), 43), ('g', (3, 2, 5), 44),
                                            ('w', (2, 5), 45), ('b', (2, 5), 46))}
        x, g, w, b = (input_tensor(name, a.shape) for name, a in arrays.items())
        for order in ('ordered', 'reassociated'):
            forward = nn.layer_norm(x, w, b, normalized_ndim=2, order=order)
            backward = nn.layer_norm_backward(x, g, forward[1], forward[2], w, normalized_ndim=2, order=order)
            full = Kernel('affine', (*forward, *backward))
            local = Kernel('input_gradient', (forward[0], backward[0]))
            for backend in ('llvm', 'c'):
                schedule = Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1), workspace_reuse=True)
                exe = self.compiler.build(full, schedule=schedule, backend=backend)
                for a, e in zip(exe(**arrays), full.interpret(**arrays)):
                    np.testing.assert_allclose(a, e, rtol=1e-5, atol=1e-5)
                with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
                    from dataclasses import replace
                    exe = self.compiler.build(local, backend=backend, pool=pool,
                        schedule=replace(schedule, threads=2, task_rows=2))
                    for a, e in zip(exe(**arrays), local.interpret(**arrays)):
                        np.testing.assert_allclose(a, e, rtol=1e-5, atol=1e-5)


if __name__ == '__main__': unittest.main()
