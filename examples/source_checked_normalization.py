"""Check a runtime scale, recover after failure, and deploy without a compiler."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import jit, load_function


def normalize(x, scale):
    assert scale > 0, 'normalization scale must be positive'
    return x / scale


def verify(function, x, scale):
    np.testing.assert_array_equal(function(x, scale), x / scale)
    scale[...] = 0
    try:
        function(x, scale)
    except RuntimeError as error:
        assert 'status' in str(error)
    else:
        raise AssertionError('invalid scale was accepted')
    scale[...] = 2
    np.testing.assert_array_equal(function(x, scale), x / scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    x, scale = np.arange(131, dtype='f4'), np.array(2, 'f4')
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary) / 'checked'
        with jit(normalize, backend=args.backend) as function:
            verify(function, x, scale)
            with function.prepare(x, scale) as call:
                call.export(destination)
        with load_function(destination) as deployed:
            verify(deployed, x, scale)
    print('SOURCE_CHECKED_NORMALIZATION_PASS', args.backend)


if __name__ == '__main__': main()
