"""Tune a source-defined update without changing the caller's initial state."""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import Buffer, Schedule, TuningConfig, TuningDatabase, atomic_add, jit, tune_cached
from aks.runtime import Compiler


def update(values: Buffer):
    return atomic_add(values, 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    values, output = np.array([5, 19, 23], 'i4'), np.array(-8, 'i4')
    references = {n: (np.array(5+n-1, 'i4'),) for n in (1, 4)}
    with tempfile.TemporaryDirectory() as directory:
        compiler = Compiler(cache_dir=Path(directory) / 'kernels')
        database = TuningDatabase(Path(directory) / 'tuning.sqlite')
        with jit(update, compiler=compiler, backend=args.backend, schedule=Schedule()) as function:
            compiled = function.compile(values)
            name, = compiled.input_names
            input_references = {n: {name: np.array([5+n, 19, 23], 'i4')} for n in (1, 4)}
            configs = (TuningConfig(Schedule(), args.backend),)
            for hit in (False, True):
                result = tune_cached(compiled.kernel, {name: values}, configs, compiler=compiler,
                    database=database, outputs=(output,), reference=references,
                    input_reference=input_references, repetitions=4, rounds=2, warmups=1,
                    rtol=0, atol=0, environment={'scope': 'source-mutable-tuning-tutorial'})
                assert result.reused == hit
                np.testing.assert_array_equal(values, [5, 19, 23])
                assert int(output) == -8
            assert int(result.call()[0]) == 5
            assert int(result.call()[0]) == 6
            np.testing.assert_array_equal(values, [7, 19, 23])
    print('SOURCE_MUTABLE_TUNING_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
