"""Train a linear layer with generated forward and explicit generated gradients."""
import argparse
import json

import torch

from aks import Kernel, Schedule, Target, input_tensor
from aks.runtime import Compiler
from aks.torch import register_kernel


def linear(backend, compiler, target, namespace='aks_linear_example', native_runtime=None, native_dispatch=False,
           native_grad_gate=False):
    a = input_tensor('a', ('m','k'))
    w = input_tensor('w', ('k','n'))
    b = input_tensor('b', ('n',))
    g = input_tensor('g', ('m','n'))
    matrix = Schedule(matrix_engine='sme',tile=(target.sme_bits//32,target.sme_bits//16,32))
    vector = Schedule(matrix_engine='sve',tile=(1,target.sve_bits//16,1))
    def register(suffix, expression, schedule):
        return register_kernel(namespace+'::'+suffix,Kernel(suffix,expression),compiler=compiler,
                               backend=backend,schedule=schedule,target=target,native_runtime=native_runtime,
                               native_dispatch=native_dispatch,native_grad_gate=native_grad_gate)
    forward = register('forward',a@w+b,matrix)
    grad_a = register('grad_a',g@w.T,matrix)
    grad_w = register('grad_w',a.T@g,matrix)
    grad_b = register('grad_b',g.sum(axis=0),vector)

    def setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs[0][:2])

    def backward(ctx, gradients):
        inputs, weight = ctx.saved_tensors
        gradient = gradients[0]
        needed = ctx.needs_input_grad[0]
        return [grad_a(gradient,weight)[0] if needed[0] else None,
                grad_w(inputs,gradient)[0] if needed[1] else None,
                grad_b(gradient)[0] if needed[2] else None]

    forward.register_autograd(backward,setup_context=setup)
    return forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('llvm','c'),default='llvm')
    parser.add_argument('--compiled',action='store_true')
    parser.add_argument('--native-entry',action='store_true')
    parser.add_argument('--native-dispatch',action='store_true')
    parser.add_argument('--native-grad-gate',action='store_true')
    parser.add_argument('--steps',type=int,default=4)
    args = parser.parse_args()
    if args.native_grad_gate: args.native_dispatch = True
    if args.steps < 1: parser.error('steps must be positive')
    torch.manual_seed(92801)
    target,compiler = Target.host(),Compiler()
    runtime = None
    if args.native_entry or args.native_dispatch:
        from aks.torch_native import NativeTorchRuntime
        runtime = NativeTorchRuntime(compiler=compiler)
    op = linear(args.backend,compiler,target,native_runtime=runtime,native_dispatch=args.native_dispatch,
                native_grad_gate=args.native_grad_gate)
    def apply(a,w,b): return op(a,w,b)[0]
    call = torch.compile(apply,backend='aot_eager',fullgraph=True,dynamic=True) if args.compiled else apply
    x,expected = torch.randn(17,9),torch.randn(17,5)
    weight,bias = torch.nn.Parameter(torch.randn(9,5)),torch.nn.Parameter(torch.randn(5))
    reference_w,reference_b = [torch.nn.Parameter(t.detach().clone()) for t in (weight,bias)]
    optimizer = torch.optim.SGD((weight,bias),lr=.01)
    reference_optimizer = torch.optim.SGD((reference_w,reference_b),lr=.01)
    losses,reference_losses = [],[]
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        loss = (call(x,weight,bias)-expected).square().mean()
        reference = (x@reference_w+reference_b-expected).square().mean()
        loss.backward()
        reference.backward()
        torch.testing.assert_close(weight.grad,reference_w.grad,rtol=3e-5,atol=3e-5)
        torch.testing.assert_close(bias.grad,reference_b.grad,rtol=3e-5,atol=3e-5)
        optimizer.step()
        reference_optimizer.step()
        losses.append(loss.item())
        reference_losses.append(reference.item())
    torch.testing.assert_close(weight,reference_w,rtol=3e-5,atol=3e-5)
    torch.testing.assert_close(bias,reference_b,rtol=3e-5,atol=3e-5)
    print(json.dumps(dict(status='passed',backend=args.backend,compiled=args.compiled,
        steps=args.steps,losses=losses,reference_losses=reference_losses,
        max_weight_error=(weight-reference_w).abs().max().item(),
        max_bias_error=(bias-reference_b).abs().max().item(),
        first_order_autograd=True,native_entry=args.native_entry or args.native_dispatch,
        native_dispatch=args.native_dispatch,native_grad_gate=args.native_grad_gate,release_accepted=False)))


if __name__ == '__main__': main()
