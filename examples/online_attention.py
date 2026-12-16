"""Generated online-softmax attention with bounded intermediate tensor storage."""

import argparse
import json

import numpy as np

from aks import CpuTopology
from examples.reference_attention import plan_attention, plan_attention_backward
from aks.pool import NativePool
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--query-length', type=int, default=129)
    parser.add_argument('--key-length', type=int, default=193)
    parser.add_argument('--tile', type=int, default=64)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--causal', action='store_true')
    parser.add_argument('--backward', action='store_true', help='also validate recomputed attention gradients')
    parser.add_argument('--execution', choices=('graph', 'loop', 'regions'))
    parser.add_argument('--parallelism', choices=('tiles', 'regions'), default='tiles')
    args = parser.parse_args()
    if min(args.query_length, args.key_length, args.tile, args.workers) < 1:
        parser.error('lengths, tile and workers must be positive')
    rng = np.random.default_rng(2409)
    q = rng.normal(size=(args.query_length, 64)).astype('f4')
    k = rng.normal(size=(args.key_length, 64)).astype('f4')
    v = rng.normal(size=(args.key_length, 48)).astype('f4')
    scores = q.astype('f8') @ k.astype('f8').T / 8
    if args.causal:
        scores = np.where(np.arange(args.query_length)[:, None] >= np.arange(args.key_length)[None, :], scores, -np.inf)
    maximum = scores.max(1, keepdims=True)
    exponential = np.exp(scores - maximum)
    denominator = exponential.sum(1, keepdims=True)
    expected = exponential / denominator @ v.astype('f8')
    lse = (maximum + np.log(denominator))[:, 0]
    compiler = Compiler()
    with NativePool(args.workers, cpus=CpuTopology.host().select(args.workers), compiler=compiler) as pool:
        plan = plan_attention(q.shape, k.shape, v.shape, compiler=compiler, target=pool.target,
                              backend=args.backend, workers=args.workers, tile=(args.tile, args.tile), causal=args.causal,
                              parallelism=args.parallelism)
        program = plan.build(compiler, pool=pool).prepare(q, k, v, buffer_checks='native', dispatch='native', execution=args.execution)
        actual, saved = program()
        np.testing.assert_allclose(actual, expected, rtol=8e-4, atol=8e-5)
        np.testing.assert_allclose(saved, lse, rtol=8e-4, atol=8e-5)
        print(json.dumps(dict(status='ONLINE_ATTENTION_PASS', backend=args.backend,
                              workspace_bytes=plan.workspace_bytes, calls=plan.call_count, execution=args.execution,
                              descriptors=getattr(program.graph, 'descriptor_count', None),
                              unique_kernels=len(plan.kernels), measured=False)))
        if args.backward:
            upstream = rng.normal(size=plan.output_shape).astype('f4')
            backward = plan_attention_backward(plan, compiler=compiler)
            derivatives = backward.build(compiler, pool=pool).prepare(q, k, v, actual, saved, upstream,
                buffer_checks='native', dispatch='native', execution=args.execution)()
            probability = exponential / denominator
            dp = upstream.astype('f8') @ v.astype('f8').T
            ds = probability * (dp-(probability*dp).sum(1, keepdims=True)) / 8
            expected_gradients = ds @ k.astype('f8'), ds.T @ q.astype('f8'), probability.T @ upstream.astype('f8')
            for result, expected_gradient in zip(derivatives, expected_gradients):
                np.testing.assert_allclose(result, expected_gradient, rtol=2e-3, atol=3e-4)
            print(json.dumps(dict(status='ONLINE_ATTENTION_BACKWARD_PASS', backend=args.backend,
                                  workspace_bytes=backward.workspace_bytes, calls=backward.call_count,
                                  unique_kernels=len(backward.kernels), measured=False)))


if __name__ == '__main__': main()
