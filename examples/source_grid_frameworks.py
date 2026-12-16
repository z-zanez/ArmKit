"""Use one source-grid expression through CPU PyTorch and DLPack."""

import argparse
import itertools

import numpy as np

from aks import jit, program_id


_names = itertools.count()


def square_with_program_offset(x):
    return x * x + program_id(0).cast('f32')


class Producer:
    def __init__(self, array): self.array, self.exports = array, 0

    def __dlpack_device__(self): return 1, 0

    def __dlpack__(self):
        self.exports += 1
        return self.array.__dlpack__()


def exercise_torch(function):
    import torch
    x = torch.arange(13, dtype=torch.float32)
    with function[4].prepare(x) as call:
        for _ in range(2):
            torch.testing.assert_close(call(), x.square() + torch.arange(4)[:, None])
            x.add_(1)
    compiled = function[4].compile(x)
    operator = compiled.register_torch('aks_grid_example::square_' + str(next(_names)))
    def setup(ctx, inputs, output): ctx.save_for_backward(inputs[0][0])
    def backward(ctx, gradients): return [2 * ctx.saved_tensors[0] * gradients[0].sum(0)]
    operator.register_autograd(backward, setup_context=setup)
    captured = torch.compile(operator, backend='aot_eager', fullgraph=True)
    x.requires_grad_(True)
    captured(x)[0].sum().backward()
    torch.testing.assert_close(x.grad, 8 * x.detach())


def exercise_dlpack(function):
    x = np.arange(13, dtype='f4')
    producer = Producer(x)
    with function[4].prepare(producer) as call:
        for _ in range(2):
            np.testing.assert_array_equal(call().numpy(), x * x + np.arange(4)[:, None])
            x += 1
        assert producer.exports == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with jit(square_with_program_offset, backend=args.backend) as function:
        exercise_torch(function)
        exercise_dlpack(function)
    print('SOURCE_GRID_FRAMEWORKS_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
