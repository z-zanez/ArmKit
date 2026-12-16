"""Source JIT with CPU tensors and an explicit generated backward formula."""

import argparse

import torch

from aks import jit


def square(x): return x*x


def square_grad(x, grad): return 2*x*grad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    function = jit(square, backend=args.backend)
    x = torch.arange(17, dtype=torch.float32)
    call = function.prepare(x)
    torch.testing.assert_close(call(), x*x)
    compiled = function.compile(x)
    forward = compiled.register_torch('aks_source_example::square')
    backward = jit(square_grad, backend=args.backend).compile(x, torch.ones_like(x)).register_torch(
        'aks_source_example::square_grad')
    def setup(ctx, inputs, output): ctx.save_for_backward(inputs[0][0])
    def gradient(ctx, grads): return [backward(ctx.saved_tensors[0], grads[0])[0]]
    forward.register_autograd(gradient, setup_context=setup)
    x.requires_grad_(True)
    captured = torch.compile(forward, backend='aot_eager', fullgraph=True)
    captured(x)[0].sum().backward()
    torch.testing.assert_close(x.grad, 2*x.detach())
    print('SOURCE_TORCH_PASS', args.backend)


if __name__ == '__main__': main()
