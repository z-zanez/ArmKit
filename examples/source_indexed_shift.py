"""Generate coordinates in a custom kernel, then mask a runtime-shifted read."""

import argparse

import numpy as np

import aks


@aks.kernel
def shifted(x, offset):
    index = aks.arange(x.shape[0]) + offset
    valid = (index >= 0) & (index < x.shape[0])
    return x.gather(index, mask=valid, other=0.)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    function = aks.jit(shifted, backend=args.backend)
    values = np.arange(35, dtype='f4')[::-1]
    offset = np.array(0, dtype='i4')
    compiled = function.compile(values, offset)
    call = compiled.prepare(values, offset)
    for amount in (-40, -2, 0, 3, 40):
        offset[...] = amount
        expected = np.array([values[i+amount] if 0 <= i+amount < values.size else 0
                             for i in range(values.size)], dtype='f4')
        np.testing.assert_array_equal(call(), expected)
    print('SOURCE_INDEXED_SHIFT_PASS', args.backend)


if __name__ == '__main__':
    main()
