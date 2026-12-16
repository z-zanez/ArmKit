"""Source-level Tensor binding, mutation tracking and registered native calls."""

import importlib.util
import itertools
import os
import weakref
import unittest
from unittest.mock import patch

import numpy as np

from aks import Schedule, jit
import test_jit_function
import test_jit_composition


HAS_TORCH = importlib.util.find_spec('torch') is not None
_names = itertools.count()


def name(): return 'aks_test_source::op_'+str(next(_names))


def abi_inputs(compiled, args):
    _, bindings, _ = compiled.function._bind(args, {})
    return tuple(bindings[name] for name in compiled.input_names)


def identity(x): return x


def square(x): return x*x


def square_grad(x, grad): return 2*x*grad


def repeated_mlp(x, a, b, bias):
    value = ((x+1) @ a+bias).relu() @ b
    return value, value


@unittest.skipUnless(HAS_TORCH, 'optional PyTorch dependency is not installed')
class TorchJITTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        fixture = test_jit_function.JITFunctionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture

    def test_zero_copy_prepare_nested_returns_and_numpy_specialization_reuse(self):
        torch = self.torch
        x = torch.arange(30, dtype=torch.float32).reshape(5, 6)[:, ::2]
        function = self.fixture.wrap(test_jit_function.structured)
        compiled = function.compile((x, x))
        self.assertIs(compiled, function.compile((x.numpy(), x.numpy())))
        outputs = (torch.empty_like(x), [torch.empty(5), torch.empty_like(x)])
        call = compiled.prepare((x, x), outputs=outputs)
        native = call.native_call.native
        self.assertEqual(native.inputs[0].ctypes.data, x.data_ptr())
        self.assertEqual(native.inputs[0].strides, tuple(s*4 for s in x.stride()))
        with patch.object(function, 'compile', side_effect=AssertionError('recompiled')):
            for _ in range(3):
                x.add_(1)
                result = call()
                self.assertIs(result[0], outputs[0])
                self.assertIsInstance(result[1], list)
                torch.testing.assert_close(result[0], x+x)
                torch.testing.assert_close(result[1][0], x.sum(1))
        self.assertGreater(outputs[0]._version, 0)

    def test_dtype_storage_empty_and_runtime_scalar(self):
        torch = self.torch
        for dtype in (torch.bool, torch.int8, torch.uint8, torch.int32, torch.float16,
                      torch.bfloat16, torch.float32, torch.float64):
            function = self.fixture.wrap(identity)
            for size in (0, 19):
                value = torch.arange(size).to(dtype)
                compiled = function.compile(value)
                from aks.torch import _numpy_view
                self.assertIs(compiled, function.compile(_numpy_view(value)))
                torch.testing.assert_close(compiled(value), value)
        function = self.fixture.wrap(test_jit_function.controlled)
        x, count = torch.arange(15, dtype=torch.float32).reshape(3, 5), torch.tensor(1, dtype=torch.int32)
        call = function.prepare(x, count)
        first = call().clone()
        count.fill_(3)
        torch.testing.assert_close(call(), first*.25)

    def test_gradient_gate_no_grad_and_version_tracking(self):
        torch = self.torch
        function = self.fixture.wrap(square)
        x = torch.arange(5, dtype=torch.float32, requires_grad=True)
        compiled = function.compile(x)
        with self.assertRaisesRegex(RuntimeError, 'autograd'): compiled.prepare(x)
        with torch.no_grad():
            call = compiled.prepare(x)
            torch.testing.assert_close(call(), x*x)
        with self.assertRaisesRegex(RuntimeError, 'autograd'): call()
        x = x.detach()
        call = compiled.prepare(x)
        y = call()
        weight = torch.ones_like(y, requires_grad=True)
        loss = (y*weight).sum()
        call()
        with self.assertRaisesRegex(RuntimeError, 'modified by an inplace operation'): loss.backward()
        with torch.inference_mode():
            torch.testing.assert_close(function(torch.ones(5)), torch.ones(5))

    def test_input_ownership_inplace_and_failure_version(self):
        torch = self.torch
        function = self.fixture.wrap(test_jit_function.affine)
        x = torch.arange(5, dtype=torch.float32)
        owner = weakref.ref(x)
        call = function.prepare(x, outputs=x)
        version = x._version
        del x
        torch.testing.assert_close(call(), torch.arange(5, dtype=torch.float32)*2+1)
        self.assertIsNotNone(owner())
        self.assertGreater(owner()._version, version)
        version = owner()._version
        with patch.object(call.native_call, 'native', side_effect=RuntimeError('partial failure')):
            with self.assertRaisesRegex(RuntimeError, 'partial failure'): call()
        self.assertGreater(owner()._version, version)

    def test_metadata_storage_workspace_and_framework_guards(self):
        torch = self.torch
        function = self.fixture.wrap(test_jit_function.affine)
        x = torch.ones(5)
        call = function.prepare(x)
        x.set_(torch.zeros(5))
        with self.assertRaisesRegex(ValueError, 'metadata'): call()
        with self.assertRaisesRegex(TypeError, 'framework'):
            self.fixture.wrap(test_jit_function.structured).compile((x, np.ones(5, 'f4')))
        with self.assertRaisesRegex(TypeError, 'outputs'):
            function.prepare(x, outputs=np.empty(5, 'f4'))
        for bad in (torch.ones(5, dtype=torch.int64), torch.ones(5, device='meta'),
                    torch.ones(5).to_sparse(), torch._neg_view(torch.ones(5))):
            with self.assertRaises((TypeError, ValueError)): function.compile(bad)
        compiled = function.compile(x)
        workspace = torch.empty(compiled.workspace_bytes, dtype=torch.uint8)
        call = compiled.prepare(x, workspace=workspace)
        torch.testing.assert_close(call(), x*2+1)
        workspace.set_(torch.empty(workspace.numel()+8, dtype=torch.uint8))
        with self.assertRaisesRegex(ValueError, 'metadata'): call()
        output = torch.empty_like(x)
        call = compiled.prepare(x, outputs=output)
        output.requires_grad_(True)
        with self.assertRaisesRegex(RuntimeError, 'autograd'): call()
        with patch('os.getpid', return_value=-1):
            with self.assertRaisesRegex(RuntimeError, 'fork'): call()

    def test_registered_source_autograd_fake_and_shape_guards(self):
        torch = self.torch
        compiled = self.fixture.wrap(square).compile(torch.ones(5, requires_grad=True))
        op = compiled.register_torch(name())
        def setup(ctx, inputs, output): ctx.save_for_backward(inputs[0][0])
        def backward(ctx, grads): return [2*ctx.saved_tensors[0]*grads[0]]
        op.register_autograd(backward, setup_context=setup)
        x = torch.arange(5, dtype=torch.float32, requires_grad=True)
        op(x)[0].sum().backward()
        torch.testing.assert_close(x.grad, 2*x.detach())
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode():
            self.assertEqual(op(torch.empty(5))[0].shape, (5,))
        with self.assertRaises((ValueError, RuntimeError)): op(torch.ones(6))

    def test_composed_registered_outputs_are_fresh_and_capture_safe(self):
        torch = self.torch
        values = tuple(torch.from_numpy(a) for a in test_jit_composition.samples())
        function = self.fixture.wrap(repeated_mlp, pool=self.fixture.fixture.pool)
        compiled = function.compile(*values)
        self.assertIsNone(compiled.schedule)
        direct = compiled.prepare(*values)
        self.assertIs(direct.outputs[0], direct.outputs[1])
        self.assertIs(direct()[0], direct.outputs[0])
        op = compiled.register_torch(name())
        operands = abi_inputs(compiled, values)
        actual = op(*operands)
        self.assertNotEqual(actual[0].data_ptr(), actual[1].data_ptr())
        expected = test_jit_composition.expected_mlp(*(a.numpy() for a in values))[0].astype('f4')
        torch.testing.assert_close(actual[0], torch.from_numpy(expected), rtol=3e-5, atol=3e-5)
        torch.testing.assert_close(actual[1], actual[0])
        saved = actual[0].clone()
        op(*operands)
        torch.testing.assert_close(actual[0], saved)
        with self.assertRaisesRegex(ValueError, 'graph runtime'):
            compiled.register_torch(name(), native_dispatch=True)
        with patch.object(self.fixture.compiler, 'build', side_effect=AssertionError('recompiled')):
            captured = torch.compile(op, backend='aot_eager', fullgraph=True)
            torch.testing.assert_close(captured(*operands)[0], saved)


@unittest.skipUnless(HAS_TORCH and os.environ.get('AKS_TORCH_TESTS') == '1', 'requires scheduled Arm/PyTorch execution')
class NativeTorchJITTests(unittest.TestCase):
    def direct_and_backward(self, backend):
        import torch
        from aks import Target
        from aks.runtime import Compiler
        options = dict(compiler=Compiler(), target=Target.host(), backend=backend)
        for dtype in (torch.bool, torch.int8, torch.uint8, torch.int32, torch.float16,
                      torch.bfloat16, torch.float32, torch.float64):
            for size in (0, 35):
                data = torch.arange(size).to(dtype)
                torch.testing.assert_close(jit(identity, **options)(data), data)
        fn = jit(square, **options)
        x = torch.arange(19, dtype=torch.float32)[::2].requires_grad_()
        forward = fn.compile(x).register_torch(name())
        backward = jit(square_grad, **options).compile(x, torch.ones_like(x)).register_torch(name())
        def setup(ctx, inputs, output): ctx.save_for_backward(inputs[0][0])
        def gradient(ctx, grads): return [backward(ctx.saved_tensors[0], grads[0])[0]]
        forward.register_autograd(gradient, setup_context=setup)
        captured = torch.compile(forward, backend='aot_eager', fullgraph=True)
        for _ in range(3):
            captured(x)[0].sum().backward()
            torch.testing.assert_close(x.grad, 2*x.detach())
            with torch.no_grad(): x.mul_(.5)
            x.grad = None
        print('NATIVE_TORCH_SOURCE_BACKWARD_PASS', backend, flush=True)

    def test_direct_and_backward_llvm(self): self.direct_and_backward('llvm')

    def test_direct_and_backward_c(self): self.direct_and_backward('c')

    def test_composed_tensor_graphs(self):
        import torch
        from aks import Target
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler, target = Compiler(), Target.host()
        with NativePool(2, compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                options = dict(compiler=compiler, target=target, backend=backend)
                values = tuple(torch.from_numpy(a) for a in test_jit_composition.samples())
                function = jit(repeated_mlp, pool=pool, **options)
                compiled = function.compile(*values)
                prepared = compiled.prepare(*values)
                registered = compiled.register_torch(name())
                operands = abi_inputs(compiled, values)
                captured = torch.compile(registered, backend='aot_eager', fullgraph=True)
                for _ in range(3):
                    expected = torch.from_numpy(test_jit_composition.expected_mlp(*(a.numpy() for a in values))[0].astype('f4'))
                    torch.testing.assert_close(prepared()[0], expected, rtol=3e-5, atol=3e-5)
                    result = captured(*operands)
                    self.assertNotEqual(result[0].data_ptr(), result[1].data_ptr())
                    torch.testing.assert_close(result[0], expected, rtol=3e-5, atol=3e-5)
                    values[0].mul_(.5)
                print('NATIVE_TORCH_SOURCE_COMPOSITION_PASS', backend, flush=True)


if __name__ == '__main__': unittest.main()
