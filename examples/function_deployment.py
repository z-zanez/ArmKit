"""Export a custom source function, or invoke it without its source compiler.

On the build machine: python examples/function_deployment.py build /path/bundle
On the target machine: python examples/function_deployment.py run /path/bundle
"""

import argparse
from pathlib import Path

import numpy as np

from aks import jit, load_function


def residual(pair, /, scale=0.5):
    x, residual = pair
    result = (x * scale + residual).relu()
    return result, [result.sum(axis=-1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'run'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    x = np.arange(21, dtype='f4').reshape(3, 7)-10
    bias = np.ones_like(x)
    if args.action == 'build':
        compiled = jit(residual, backend=args.backend).compile((x, bias))
        compiled.export(args.directory)
    else:
        with load_function(args.directory) as function:
            result, nested = function((x, bias))
            expected = np.maximum(x*.5+bias, 0)
            np.testing.assert_allclose(result, expected)
            np.testing.assert_allclose(nested[0], expected.sum(axis=-1))
        print('FUNCTION_DEPLOYMENT_PASS')


if __name__ == '__main__': main()
