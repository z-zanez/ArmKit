"""CPU DLPack source JIT, replay and compiler-free source deployment."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import jit, load_function


class Producer:
    def __init__(self, array): self.array, self.exports = array, 0
    def __dlpack_device__(self): return 1, 0
    def __dlpack__(self):
        self.exports += 1
        return self.array.__dlpack__()


def normalize(x, epsilon=0.125):
    result = x / (x.abs().max(-1, keepdims=True)+epsilon)
    return result, [result.sum(-1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    array = np.arange(35, dtype='f4').reshape(5, 7)[:, ::-1]
    producer = Producer(array)
    function = jit(normalize, backend=args.backend)
    call = function.prepare(producer)
    for _ in range(3):
        result, nested = call()
        expected = array/(np.max(np.abs(array), axis=-1, keepdims=True)+.125)
        np.testing.assert_allclose(result.numpy(), expected)
        np.testing.assert_allclose(nested[0].numpy(), expected.sum(-1), rtol=2e-5)
        array *= .5
    assert producer.exports == 1
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary)/'normalize'
        call.export(destination)
        with load_function(destination) as loaded:
            np.testing.assert_allclose(loaded(producer)[0].numpy(), array/(np.max(np.abs(array),axis=-1,keepdims=True)+.125))
    print('SOURCE_DLPACK_EXAMPLE_PASS', args.backend)


if __name__ == '__main__': main()
