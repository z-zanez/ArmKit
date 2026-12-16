"""Export once, then train through PyTorch in a separate compiler-free process."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import torch

from aks import Kernel, OperatorBundle, Schedule, Target, export_bundle, input_tensor
from aks.runtime import Compiler
from aks.torch import register_executable


def export(directory, backend):
    directory.mkdir(parents=True, exist_ok=False)
    a,w,b,g = (input_tensor('a',(17,9)), input_tensor('w',(9,5)),
               input_tensor('b',(5,)), input_tensor('g',(17,5)))
    target, compiler = Target.host(), Compiler()
    matrix = Schedule(matrix_engine='sme', tile=(target.sme_bits//32,target.sme_bits//16,32))
    vector = Schedule(matrix_engine='sve', tile=(1,target.sve_bits//16,1))
    for name,expr,schedule in (('forward',a@w+b,matrix), ('grad_a',g@w.T,matrix),
                               ('grad_w',a.T@g,matrix), ('grad_b',g.sum(axis=0),vector)):
        executable = compiler.build(Kernel(name,expr), backend=backend, schedule=schedule, target=target)
        export_bundle(executable, directory/name)
    return dict(status='exported', backend=backend, operators=4, release_accepted=False)


def run(directory, compiled):
    operators = {name: register_executable('aks_aot_example::'+name, OperatorBundle(directory/name).load())
                 for name in ('forward','grad_a','grad_w','grad_b')}
    def setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs[0][:2])
    def backward(ctx, gradients):
        a,w = ctx.saved_tensors
        g, = gradients
        needed = ctx.needs_input_grad[0]
        return [operators['grad_a'](g,w)[0] if needed[0] else None,
                operators['grad_w'](a,g)[0] if needed[1] else None,
                operators['grad_b'](g)[0] if needed[2] else None]
    operators['forward'].register_autograd(backward, setup_context=setup)
    def forward(a,w,b): return operators['forward'](a,w,b)[0]
    call = torch.compile(forward, backend='aot_eager', fullgraph=True) if compiled else forward
    torch.manual_seed(92801)
    x,expected = torch.randn(17,9,requires_grad=True),torch.randn(17,5)
    weight,bias = torch.nn.Parameter(torch.randn(9,5)),torch.nn.Parameter(torch.randn(5))
    reference_x,reference_w,reference_b = [torch.nn.Parameter(t.detach().clone()) for t in (x,weight,bias)]
    optimizer = torch.optim.SGD((x,weight,bias),lr=.01)
    reference_optimizer = torch.optim.SGD((reference_x,reference_w,reference_b),lr=.01)
    losses,reference_losses = [],[]
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        loss = (call(x,weight,bias)-expected).square().mean()
        reference = (reference_x@reference_w+reference_b-expected).square().mean()
        loss.backward(); reference.backward()
        for actual,expected_parameter in zip((x,weight,bias),(reference_x,reference_w,reference_b)):
            torch.testing.assert_close(actual.grad,expected_parameter.grad,rtol=3e-5,atol=3e-5)
        optimizer.step(); reference_optimizer.step()
        losses.append(loss.item()); reference_losses.append(reference.item())
    errors = []
    for actual,expected_parameter in zip((x,weight,bias),(reference_x,reference_w,reference_b)):
        torch.testing.assert_close(actual,expected_parameter,rtol=3e-5,atol=3e-5)
        errors.append((actual-expected_parameter).abs().max().item())
    return dict(status='passed',compiled=compiled,steps=4,losses=losses,reference_losses=reference_losses,
                max_input_error=errors[0],max_weight_error=errors[1],max_bias_error=errors[2],
                compiler_guarded=True,specializations={k:v.cache_info()['specializations'] for k,v in operators.items()},
                release_accepted=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('export','run'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('--backend', choices=('llvm','c'), default='llvm')
    parser.add_argument('--compiled', action='store_true')
    args = parser.parse_args()
    if args.mode == 'export':
        result = export(args.directory,args.backend)
    else:
        # Fail any accidental compiler use, including discovery in a fresh process.
        with ExitStack() as guards:
            for method in ('aks.runtime.Compiler.__init__','aks.runtime.Compiler.build','aks.runtime.Toolchain.discover'):
                guards.enter_context(patch(method,side_effect=AssertionError('compiler use forbidden during AOT deployment')))
            result = run(args.directory,args.compiled)
    print(json.dumps(result))


if __name__ == '__main__': main()
