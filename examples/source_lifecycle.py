"""Custom multistage source, prepared replay and deployment with default resources."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import jit, load_function


def project(x, left, right, bias):
    hidden = ((x + 1) @ left + bias).relu()
    return hidden @ right, [hidden.sum(1), hidden]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    rng = np.random.default_rng(408)
    arrays = tuple(rng.normal(size=shape).astype('f4')*.25
                   for shape in ((5, 7), (7, 11), (11, 3), (11,)))
    x, left, right, bias = arrays
    hidden = np.maximum((x.astype('f8')+1) @ left.astype('f8') + bias, 0)
    expected = (hidden @ right.astype('f8'), [hidden.sum(1), hidden])

    def check(result):
        for actual, reference in ((result[0], expected[0]), *zip(result[1], expected[1])):
            np.testing.assert_allclose(actual, reference, rtol=3e-5, atol=3e-5)

    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary)/'projection'
        with jit(project, backend=args.backend) as function:
            compiled = function.compile(*arrays)
            print('stages:', [schedule.matrix_engine for schedule in compiled.stage_schedules])
            with compiled.prepare(*arrays) as call:
                check(call())
                check(call())
                call.export(destination)
        with load_function(destination) as deployed:
            check(deployed(*arrays))
    print('SOURCE_LIFECYCLE_EXAMPLE_PASS', args.backend)


if __name__ == '__main__': main()
