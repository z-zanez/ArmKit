import unittest

from aks import Kernel, Schedule, Target, fft, input_tensor
from aks.arm import lower_sve
from aks.control_flow import loop_region
from aks.indexed_pairs import analyze


def blocks(instructions):
    for instruction in instructions:
        yield instruction
        yield from blocks(instruction.body)


class ButterflyContractTests(unittest.TestCase):
    def test_selection_follows_vector_width(self):
        for bits in (128, 256, 384, 512, 768):
            lanes = bits//32
            for length in (16, 32, 64, 128, 256):
                real, imag = (input_tensor(name, (3, length)) for name in ('real', 'imag'))
                graph = Kernel('radix', fft._radix_stages(real, imag, fft.plan_fft(length)))
                program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, lanes, 1)),
                    Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits))
                tiled = [block for block in blocks(program.body) if 'register_pair_stages' in block.attrs]
                self.assertEqual(bool(tiled), length >= 4*lanes)
                if lanes & (lanes-1):
                    self.assertFalse(any(ins.op == 'arm_workspace_store'
                                         for block in tiled for ins in blocks(block.body)))

    def test_modified_arithmetic_keeps_the_same_access_dependencies(self):
        real, imag = (input_tensor(name, (2, 128)) for name in ('real', 'imag'))
        node = fft._radix_stages(real, imag, fft.plan_fft(128))[0]
        region = loop_region(node)
        modified = Kernel(region.name, (region.outputs[0]+1, region.outputs[1]))
        self.assertIsNotNone(analyze(node, modified))


if __name__ == '__main__':
    unittest.main()
