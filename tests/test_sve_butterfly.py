import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, fft, for_loop, input_tensor, jit
from aks.arm import lower_sve
from aks.control_flow import loop_region
from aks.runtime import Compiler
from aks.indexed_pairs import analyze
import aks.sve_indexed_pairs as paired


def transform(real, imag, inverse):
    if inverse:
        return fft.ifft(real, imag)
    return fft.fft(real, imag)


def instructions(block):
    for instruction in block:
        yield instruction
        yield from instructions(instruction.body)


class ButterflyTests(unittest.TestCase):
    def test_structural_match_and_stage_count(self):
        for shape in ((4,), (2, 8), (2, 3, 64), (1, 256)):
            real, imag = (input_tensor(name, shape) for name in ('real', 'imag'))
            for inverse in (False, True):
                for order in ('time', 'frequency'):
                    outputs = fft._radix_stages(real, imag, fft.plan_fft(shape[-1]),
                        inverse=inverse, decimation=order)
                    bits = list(range(shape[-1].bit_length()-1))
                    stages = analyze(outputs[0], loop_region(outputs[0]))
                    self.assertEqual([s.bit for s in stages], bits if order == 'time' else bits[::-1])
                    graph = Kernel('stages', outputs)
                    program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, 16, 1)),
                        Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))
                    depths = [item.attrs['register_pair_stages'] for item in instructions(program.body)
                              if 'register_pair_stages' in item.attrs]
                    if shape[-1] >= 64:
                        self.assertEqual(sum(depths), shape[-1].bit_length()-1)
                        self.assertLessEqual(max(depths), 2)
                    else:
                        self.assertEqual(depths, [])

    def test_unrelated_recurrences_do_not_match(self):
        real, imag = (input_tensor(name, (2, 32)) for name in ('real', 'imag'))
        outputs = for_loop(5, (real, imag), lambda iteration, first, second: (first+second, first-second))
        self.assertIsNone(analyze(outputs[0], loop_region(outputs[0])))
        real, imag = (input_tensor(name, (2, 32), 'f64') for name in ('real', 'imag'))
        outputs = fft._radix_stages(real, imag, fft.plan_fft(32))
        self.assertIsNone(analyze(outputs[0], loop_region(outputs[0])))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeButterflyTests(unittest.TestCase):
    def test_signed_zeros_tail_batch_and_replay(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'register-butterfly')
        for backend in ('c', 'llvm'):
            for length in (4, 8, 32, 64, 128, 256):
                arrays = [np.random.default_rng(axis+length).normal(size=(3, length)).astype('f4')[:, ::-1]
                          for axis in range(2)]
                inverse = length in (8, 32, 128)
                with patch.object(paired, 'lower', lambda *args: None):
                    previous = jit(transform, backend=backend, compiler=compiler)
                    before = previous.prepare(*arrays, inverse)
                current = jit(transform, backend=backend, compiler=compiler)
                after = current.prepare(*arrays, inverse)
                try:
                    for zeros in (False, True):
                        if zeros:
                            for axis, array in enumerate(arrays):
                                array[...] = 0.
                                array[:, axis::2] = -0.
                        original = [array.copy() for array in arrays]
                        expected, actual = before(), after()
                        for first, second in zip(expected, actual):
                            np.testing.assert_array_equal(first.view('u4'), second.view('u4'))
                        for first, second in zip(original, arrays):
                            np.testing.assert_array_equal(first.view('u4'), second.view('u4'))
                finally:
                    before.close()
                    after.close()
                    previous.close()
                    current.close()


if __name__ == '__main__':
    unittest.main()
