"""Checked matrix stages through the ordinary source, replay and deployment API."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

from aks import jit, load_function


def projection(x, left, right, valid, threshold):
    assert valid, 'projection input rejected'
    hidden = (x @ left).relu()
    assert hidden.sum(1).sum(0) > threshold, 'projection intermediate rejected'
    return hidden @ right, hidden.sum(1)


def inputs():
    return (np.arange(35, dtype='f4').reshape(5, 7) / 35,
            np.arange(77, dtype='f4').reshape(7, 11) / 77 - .5,
            np.arange(33, dtype='f4').reshape(11, 3) / 33 - .5,
            np.array(True), np.array(-1., 'f4'))


def compare(actual, values):
    x, left, right, _, _ = values
    hidden = np.maximum(x @ left, 0)
    for value, reference in zip(actual, (hidden @ right, hidden.sum(1))):
        np.testing.assert_allclose(value, reference, rtol=3e-5, atol=3e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--consume', type=Path)
    args = parser.parse_args()
    values = inputs()
    if args.consume is not None:
        with patch('aks.runtime.Compiler.__init__', side_effect=AssertionError('consumer used compiler')):
            with load_function(args.consume) as deployed:
                compare(deployed(*values), values)
        print('CHECKED_PROJECTION_CONSUMER_PASS', flush=True)
        return
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary) / 'checked-projection'
        with jit(projection, backend=args.backend) as function:
            compiled = function.compile(*values)
            assert compiled.schedule is None
            assert compiled.executable.plan.dependencies
            with compiled.prepare(*values) as call:
                compare(call(), values)
                for changed, invalid in ((values[3], False), (values[4], 1e6)):
                    original = changed.copy()
                    changed[...] = invalid
                    try:
                        call()
                    except RuntimeError as error:
                        assert 'status' in str(error)
                    else:
                        raise AssertionError('invalid input was accepted')
                    changed[...] = original
                    compare(call(), values)
                call.export(destination)
        environment = dict(os.environ, AKS_CC=str(Path(temporary) / 'compiler-disabled'))
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--consume', str(destination)],
                       env=environment, check=True, timeout=120)
    print('SOURCE_CHECKED_PROJECTION_PASS', args.backend, flush=True)


if __name__ == '__main__':
    main()
