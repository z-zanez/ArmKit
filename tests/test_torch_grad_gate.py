import cProfile
import pstats
import unittest

from aks import Kernel, input_tensor
import test_torch_dispatch as dispatcher_tests


class NativeGradGateTests(dispatcher_tests.NativeDispatcherTests):
    grad_gate = True

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.root = cls.root.parent / 'native-grad-gate'
        cls.root.mkdir(parents=True,exist_ok=True)

    def test_grad_modes_and_no_python_autograd_on_warm_calls(self):
        torch = self.torch
        op = self.make(Kernel('grad_gate_modes',input_tensor('x',(5,))*2))
        op.register_autograd(lambda ctx,gs:[gs[0]*2])
        plain = torch.randn(5)
        tracked = plain.clone().requires_grad_()
        op.precompile(plain)
        for context,value in ((torch.enable_grad,plain),(torch.no_grad,tracked),(torch.inference_mode,tracked)):
            with context():
                profile = cProfile.Profile()
                profile.enable()
                result = op(value)[0]
                profile.disable()
                torch.testing.assert_close(result,plain*2)
                self.assertFalse(result.requires_grad)
                functions = {key[2] for key in pstats.Stats(profile).stats}
                self.assertFalse({'autograd_impl','forward_no_grad'} & functions)
        op(tracked)[0].sum().backward()
        torch.testing.assert_close(tracked.grad,torch.full_like(tracked,2))
        with self.assertRaisesRegex((ValueError,RuntimeError),'view bits'):
            op(torch._neg_view(tracked))
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(plain,torch.ones_like(plain))
            with self.assertRaisesRegex(RuntimeError,'forward-mode AD'): op(dual)

    def test_saved_tensors_versions_and_double_backward(self):
        torch = self.torch
        x = input_tensor('x',(5,))
        op = self.make(Kernel('grad_gate_square',x*x))
        def setup(ctx,inputs,output): ctx.save_for_backward(inputs[0][0])
        op.register_autograd(lambda ctx,gs:[2*ctx.saved_tensors[0]*gs[0]],setup_context=setup)
        value = torch.randn(5,requires_grad=True)
        first = torch.autograd.grad(op(value)[0].sum(),value,create_graph=True)[0]
        torch.testing.assert_close(first,2*value)
        torch.testing.assert_close(torch.autograd.grad(first.sum(),value)[0],torch.full_like(value,2))
        result = op(value)[0]
        with torch.no_grad(): value.add_(1)
        with self.assertRaisesRegex(RuntimeError,'modified by an inplace'): result.sum().backward()


if __name__ == '__main__': unittest.main()
