"""Composed attention expression; not a FlashAttention implementation."""

import argparse

import numpy as np

from aks import CpuTopology, Schedule, Target, input_tensor, kernel, nn, plan_composition


@kernel
def attention(q, k, v):
    scores = (q @ k.transpose(0, 1, 3, 2)) * (1 / 4)
    return nn.softmax(scores) @ v


def main():
    from aks.runtime import Compiler
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--mixed', action='store_true', help='partition into SME/SVE kernels in one native graph')
    args = parser.parse_args()
    rng = np.random.default_rng(1702)
    arrays = {name: rng.normal(size=shape).astype('f4') for name, shape in
              (('q', (2, 3, 5, 16)), ('k', (2, 1, 7, 16)), ('v', (2, 1, 7, 9)))}
    graph = attention.trace(*(input_tensor(name, a.shape) for name, a in arrays.items()))
    q, k, v = (arrays[name].astype('f8') for name in ('q', 'k', 'v'))
    scores = (q @ k.swapaxes(-1, -2)) / 4
    probabilities = np.exp(scores - scores.max(-1, keepdims=True))
    probabilities /= probabilities.sum(-1, keepdims=True)
    expected = probabilities @ v
    if args.mixed:
        from aks.pool import NativePool
        compiler = Compiler()
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            plan = plan_composition(graph, compiler=compiler, target=pool.target, backend=args.backend, workers=2)
            program = plan.build(compiler, pool=pool).prepare(**arrays)
            np.testing.assert_allclose(program()[0], expected, rtol=3e-4, atol=3e-5)
            print('MIXED_ATTENTION_EXPRESSION_PASS', args.backend,
                  [s.schedule.matrix_engine for s in plan.stages], plan.workspace_bytes)
        return
    target = Target.host()
    exe = Compiler().build(graph, backend=args.backend, schedule=Schedule(
        matrix_engine='sve', tile=(2, target.sve_bits//32, 1), workspace_reuse=True))
    np.testing.assert_allclose(exe(**arrays)[0], expected, rtol=1e-5, atol=1e-5)
    print('BATCHED_ATTENTION_EXPRESSION_PASS', args.backend)


if __name__ == '__main__': main()
