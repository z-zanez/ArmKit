import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, fp32_gemm_candidates, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter


TILES = tuple((r, v) for r in (1, 2, 4, 8) for v in (1, 2, 3, 4) if r * v <= 16)
MODES = ('masked', 'split', 'split-full')


def instructions(body):
    for op in body:
        yield op
        yield from instructions(op.body or [])


class SplitGemmTests(unittest.TestCase):
    def test_exact_tail_accumulators_and_predicate_hoisting(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        for mode in MODES[1:]:
            kernel = Kernel('tails', input_tensor('a', (5, 7)) @ input_tensor('b', (7, 67)))
            program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(4, 64, 1), vector_loop=mode), target)
            operations = list(instructions(program.body))
            groups = [op for op in operations if op.op == 'reduce_group']
            self.assertEqual([len(op.attrs['accs']) for op in groups], [16, 4, 4, 1])
            self.assertTrue(all(op.attrs['extent'] == 7 for op in groups))
            self.assertEqual(sum(op.op == 'arm_store' for op in operations), 25)
            self.assertFalse(any(op.op in ('select', 'if') for op in operations))
            predicates = [op for op in operations if op.op in ('arm_predicate', 'arm_full_predicate')]
            self.assertEqual(len(predicates), 2)
            self.assertTrue(all(op in program.body for op in predicates))
            self.assertEqual(sum(op.op == 'arm_full_predicate' for op in predicates), int(mode == 'split-full'))
            for emitter in (VectorCEmitter(), VectorLLVMEmitter()):
                self.assertTrue(emitter.emit(program))

    def test_all_tiles_widths_and_empty_shapes(self):
        for bits in (128, 256, 512, 1024, 2048):
            lanes = bits // 32
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            for rows, vectors in TILES:
                for mode in MODES[1:]:
                    for m, n, k in ((rows + 1, lanes * vectors + 1, 3), (1, 1, 0), (0, 7, 3), (7, 0, 3)):
                        kernel = Kernel('sizes', input_tensor('a', (m, k)) @ input_tensor('b', (k, n)))
                        program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(rows, lanes * vectors, 1), vector_loop=mode), target)
                        if not m or not n:
                            self.assertEqual(program.body, [])
                        for emitter in (VectorCEmitter(), VectorLLVMEmitter()):
                            self.assertTrue(emitter.emit(program))

    def test_candidates_preserve_requested_order(self):
        for bits in (128, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            configs = fp32_gemm_candidates(target, sve_tiles=TILES, sve_loops=MODES)
            self.assertEqual(len(configs), 42)
            self.assertEqual([(c.schedule.vector_loop, c.schedule.tile) for c in configs],
                             [(mode, (r, bits // 32 * v, 1)) for mode in MODES for r, v in TILES])
            self.assertEqual(len(set(configs)), 42)

    def test_bad_options_fail_before_target_filter(self):
        for value in (None, (), '1,4', ((True, 1),), ((3, 1),), ((8, 4),), ((1, 0),), ((1, 1), (1, 1)), ((1,),), ({},)):
            with self.subTest(tiles=value), self.assertRaisesRegex(ValueError, 'sve_tiles'):
                fp32_gemm_candidates(Target('other'), sve_tiles=value)
        for value in (None, (), 'split', ('split', 'split'), ('other',), ([],), (1,)):
            with self.subTest(modes=value), self.assertRaisesRegex(ValueError, 'sve_loops'):
                fp32_gemm_candidates(Target('other'), sve_loops=value)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated SVE machine')
class SplitGemmNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get('AKS_TEST_ARTIFACTS')
        cls.compiler = Compiler(cache_dir=str(Path(retained) / 'sve-gemm-split') if retained else cls.temporary.name)
        cls.target = Target.host()
        cls.rng = np.random.default_rng(92581)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def check(self, kernel, arrays, expected, rows=4, vectors=4, inspect=False):
        result = None
        for backend in ('llvm', 'c'):
            for mode in MODES:
                executable = self.compiler.build(kernel.bind(arrays), backend=backend, target=self.target,
                    schedule=Schedule(matrix_engine='sve', tile=(rows, self.target.sve_bits // 32 * vectors, 1), vector_loop=mode))
                size = expected.size
                storage = np.full(size + 32, 12345, 'f4')
                output = storage[16:16 + size].reshape(expected.shape)
                workspace_owner = np.full(executable.workspace_bytes + 128, 165, 'u1')
                workspace = workspace_owner[64:-64]
                originals = {name: a.copy() for name, a in arrays.items()}
                call = executable.prepare(**arrays, outputs=(output,), workspace=workspace)
                output.fill(np.nan)
                call()
                np.testing.assert_allclose(output, expected, rtol=3e-5, atol=3e-5, equal_nan=False)
                np.testing.assert_array_equal(storage[:16], 12345)
                np.testing.assert_array_equal(storage[-16:], 12345)
                np.testing.assert_array_equal(workspace_owner[:64], 165)
                np.testing.assert_array_equal(workspace_owner[-64:], 165)
                for name in arrays:
                    np.testing.assert_array_equal(arrays[name], originals[name])
                if all(a.flags.c_contiguous for a in arrays.values()) and len(arrays) == 2:
                    np.testing.assert_array_equal(workspace, 165)
                if result is None:
                    result = output.copy()
                np.testing.assert_array_equal(output, result)
                if inspect:
                    objdump = Path(self.compiler.identity['compiler']).with_name('llvm-objdump')
                    assembly = subprocess.run([str(objdump), '-d', str(executable.library)], check=True,
                                              capture_output=True, text=True).stdout
                    self.assertIn('fmla', assembly)
                    self.assertNotIn('smstart', assembly)
                    self.assertNotIn('cblas', assembly)
                    (executable.library.parent / 'assembly.txt').write_text(assembly)

    def test_every_tile(self):
        for rows, vectors in TILES:
            m, n, k = rows + 1, self.target.sve_bits // 32 * vectors + 3, 13
            a, b = self.rng.normal(size=(m, k)).astype('f4'), self.rng.normal(size=(k, n)).astype('f4')
            kernel = Kernel('all_tiles', input_tensor('a', a.shape) @ input_tensor('b', b.shape))
            self.check(kernel, {'a': a, 'b': b}, a.astype('f8') @ b.astype('f8'), rows, vectors)

    def test_tiny_empty_and_exact_shapes(self):
        for m, n, k in ((1, 1, 1), (3, 7, 5), (8, 128, 17), (7, 17, 0), (0, 19, 3), (17, 0, 3)):
            a, b = self.rng.normal(size=(m, k)).astype('f4'), self.rng.normal(size=(k, n)).astype('f4')
            kernel = Kernel('edge_shapes', input_tensor('a', a.shape) @ input_tensor('b', b.shape))
            self.check(kernel, {'a': a, 'b': b}, a.astype('f8') @ b.astype('f8'))

    def test_negative_strides_transpose_fused_epilogue(self):
        a = self.rng.normal(size=(13, 34)).astype('f4')[:, ::-2]
        b = self.rng.normal(size=(134, 13)).astype('f4')[::-2]
        bias = self.rng.normal(size=134).astype('f4')[::-2]
        x, y, z = input_tensor('a', a.shape), input_tensor('b', b.shape), input_tensor('bias', bias.shape)
        kernel = Kernel('strided_fusion', (x.T @ y.T + z).relu())
        expected = np.maximum(a.astype('f8').T @ b.astype('f8').T + bias, 0)
        self.check(kernel, {'a': a, 'b': b, 'bias': bias}, expected)

    def test_retained_machine_code(self):
        a, b = self.rng.normal(size=(5, 13)).astype('f4'), self.rng.normal(size=(13, 67)).astype('f4')
        kernel = Kernel('split_assembly', input_tensor('a', a.shape) @ input_tensor('b', b.shape))
        self.check(kernel, {'a': a, 'b': b}, a.astype('f8') @ b.astype('f8'), inspect=True)


if __name__ == '__main__':
    unittest.main()
