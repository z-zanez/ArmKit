"""Compose stable selection and normalization from public DSL operations."""

import argparse

import numpy as np

from aks import Schedule, Target, input_tensor, kernel


@kernel
def selected_probabilities(scores, k=5):
    values, indices = scores.topk(k)
    weights = (values - values.max(axis=-1, keepdims=True)).exp()
    return indices, weights / weights.sum(axis=-1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--selection-block', type=int, default=0)
    args = parser.parse_args()
    from aks.runtime import Compiler
    target = Target.host()
    graph = selected_probabilities.trace(input_tensor('scores', (7, 67)))
    executable = Compiler().build(graph, backend=args.backend, schedule=Schedule(
        matrix_engine='sve', tile=(2, target.sve_bits // 32, 1), workspace_reuse=True,
        selection_block=args.selection_block))
    values = np.random.default_rng(1001).integers(-3, 4, (7, 67)).astype('f4')
    indices, weights = executable(scores=values)
    expected_indices = np.argsort(-values, axis=-1, kind='stable')[:, :5].astype('i4')
    selected = np.take_along_axis(values, expected_indices, axis=-1)
    expected = np.exp(selected - selected.max(axis=-1, keepdims=True))
    expected /= expected.sum(axis=-1, keepdims=True)
    np.testing.assert_array_equal(indices, expected_indices)
    np.testing.assert_allclose(weights, expected, rtol=3e-6, atol=3e-7)
    print('TOPK_NORMALIZATION_PASS', args.backend, 'workspace_bytes=', executable.workspace_bytes)


if __name__ == '__main__': main()
