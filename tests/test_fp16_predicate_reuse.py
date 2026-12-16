from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, block_scaled_matmul, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter


def walk(body):
    for instruction in body:
        yield instruction
        yield from walk(instruction.body)


class PackedPredicateLoweringTests(unittest.TestCase):
    def test_predicate_bit_sampling(self):
        for bits in range(128, 2049, 128):
            lanes = bits // 32
            for width in (8, 16):
                group = 32 // width
                for remaining in range(-lanes, 4 * lanes + 1):
                    packed = [index < group * remaining for index in range(bits // width)]
                    self.assertEqual(packed[::group], [index < remaining for index in range(lanes)])

    def test_all_types_tiles_and_emitters(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            target = Target('aarch64-linux-gnu', features=('sme', 'sve', 'sve2',
                'sme-i8i32', 'sme-f16f32', 'sme-b16f32'), sme_bits=bits)
            for dtype, grouped, paired in (('i8', False, False), ('f16', False, False),
                    ('bf16', False, False), ('i8', True, False), ('i8', True, True)):
                a, b = input_tensor('a', (17, 9), dtype), input_tensor('b', (9, 65), dtype)
                value = (block_scaled_matmul(a, b, input_tensor('sa', (3, 2)),
                    input_tensor('sb', (2, 6)), block=(7, 11, 7)) if grouped else a @ b)
                for tiles in range(1, 3 if paired else 5):
                    schedule = Schedule(matrix_engine='sme', tile=(lanes, tiles * lanes, 32),
                        pair_scale_groups=paired, **({'bf16_mode': 'sme-standard'} if dtype == 'bf16' else {}))
                    for order in ('row-major', 'column-major'):
                        program = lower_sme(Kernel('predicate_reuse', value),
                                            replace(schedule, tile_order=order), target)
                        instructions = list(walk(program.body))
                        self.assertEqual(sum(i.op == 'arm_predicate_words' for i in instructions), tiles)
                        self.assertFalse(any(i.op == 'arm_predicate' for i in instructions))
                        c, llvm = ArmCEmitter().emit(program), ArmLLVMEmitter().emit(program)
                        self.assertNotIn('svwhilelt_b32', c)
                        self.assertNotIn('whilelt.nxv4i1', llvm)
                        self.assertIn('convert.from.svbool.nxv4i1', llvm)
                        self.assertEqual('convert.to.svbool.nxv8i1' in llvm, dtype != 'i8')


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME')
class PackedPredicateNativeTests(unittest.TestCase):
    def test_tail_masks_guarded_outputs(self):
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as directory:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', directory)) / 'packed-predicates'
            compiler = Compiler(cache_dir=root)
            lanes = Target.host().sme_bits // 32
            for backend in ('llvm', 'c'):
                for dtype, storage in (('i8', np.int8), ('f16', np.float16)):
                    for n in (2, lanes - 1, lanes + 2, 2 * lanes - 1, 2 * lanes + 1, 4 * lanes + 1):
                        a = (np.arange(17 * 9).reshape(17, 9) % 7 - 3).astype(storage)
                        b = (np.arange(9 * n).reshape(9, n) % 5 - 2).astype(storage)
                        kernel = Kernel('predicate_tails', input_tensor('a', a.shape, dtype) @
                                        input_tensor('b', b.shape, dtype))
                        schedule = Schedule(matrix_engine='sme', tile=(lanes, 4 * lanes, 32))
                        exe = compiler.build(kernel, backend=backend, schedule=schedule)
                        output = np.full(17 * n + 32, 12345, 'i4' if dtype == 'i8' else 'f4')
                        view = output[16:-16].reshape(17, n)
                        exe(a=a, b=b, outputs=(view,))
                        np.testing.assert_array_equal(view, a.astype('i4') @ b.astype('i4'))
                        np.testing.assert_array_equal(output[:16], 12345)
                        np.testing.assert_array_equal(output[-16:], 12345)


if __name__ == '__main__':
    unittest.main()
