"""Ordinary gathers retain safe narrow indices and wide-stride fallbacks."""
import os
from pathlib import Path
import subprocess
import unittest

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorLLVMEmitter


class NarrowGatherTests(unittest.TestCase):
    def test_safe_indices_and_wide_fallbacks(self):
        from llvmlite import binding
        for dtype in ('f32', 'i32', 'f16', 'bf16', 'i8', 'u8', 'bool'):
            for bits in (128, 512, 2048):
                x = input_tensor('x', (257,), dtype)
                i = input_tensor('i', (33,), 'i32')
                graph = Kernel('narrow_lookup', x.gather(i))
                target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
                program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, bits//32, 1)), target)
                source = VectorLLVMEmitter().emit(program)
                binding.parse_assembly(source).verify()
                suffix = '' if dtype in ('i8', 'u8', 'bool') else '.index'
                self.assertIn('llvm.aarch64.sve.ld1.gather.sxtw' + suffix + '.', source)
                self.assertIn('llvm.masked.gather.', source)
                self.assertIn('mul <vscale x 4 x i64>', source)
                self.assertIn('icmp sge i64', source)
                self.assertIn('icmp sle i64', source)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeNarrowGatherTests(unittest.TestCase):
    def test_narrow_gathers_reach_machine_code(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        target = Target.host()
        objdump = Path(compiler.identity['compiler']).with_name('llvm-objdump')
        for dtype, mnemonic in (('f32', 'ld1w'), ('i32', 'ld1w'), ('f16', 'ld1h'),
                                ('bf16', 'ld1h'), ('i8', 'ld1b'), ('u8', 'ld1b'), ('bool', 'ld1b')):
            x, i = input_tensor('x', (257,), dtype), input_tensor('i', (33,), 'i32')
            exe = compiler.build(Kernel('narrow_machine_'+dtype, x.gather(i)), backend='llvm',
                                 schedule=Schedule(matrix_engine='sve', tile=(1, target.sve_bits//32, 1)))
            assembly = subprocess.run([str(objdump), '--disassemble-symbols=aks_kernel',
                                       '--no-show-raw-insn', str(exe.library)],
                                      check=True, text=True, capture_output=True).stdout
            self.assertRegex(assembly, mnemonic + r'[^\n]*\[x\d+, z\d+\.s, (?:sxtw|uxtw)')


if __name__ == '__main__':
    unittest.main()
