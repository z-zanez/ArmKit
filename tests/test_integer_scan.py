import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.sve_reduction import SVEReductionLowerer
from test_scan import instructions, reference
import test_scan


class IntegerScanTests(unittest.TestCase):
    def test_vector_tree_boundaries_and_workspace(self):
        for bits in (128, 256, 384, 512, 2048):
            lanes = bits // 32
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = Schedule(matrix_engine='sve', tile=(1, lanes, 1))
            for dtype in ('i8', 'u8', 'i32'):
                for size in (lanes - 1, lanes, lanes + 1, 3 * lanes + 3):
                    for exclusive in (False, True):
                        for reverse in (False, True):
                            x = input_tensor('x', (2, 3, size), dtype)
                            k = Kernel('prefix', x.cumsum(exclusive=exclusive, reverse=reverse))
                            p = lower_sve(k, schedule, target)
                            ops = list(instructions(p.body))
                            trees = [i for i in ops if i.attrs.get('scan_engine') == 'sve-integer-prefix']
                            self.assertEqual(len(trees), int(size >= lanes))
                            if trees:
                                self.assertEqual(trees[0].attrs['extent'], (size + lanes - 1) // lanes)
                                stages = list(instructions(trees[0].body))
                                self.assertEqual(sum(i.op == 'arm_table_i32' for i in stages),
                                    (lanes - 1).bit_length() + int(exclusive) + 2 * int(reverse))
                                self.assertEqual(trees[0].attrs['acc'].dtype, 'i32')
                            with patch.object(SVEReductionLowerer, 'vector_scan', SVEReductionLowerer.scalar_scan):
                                old = lower_sve(k, schedule, target)
                            # Vector input views reserve an existing stride-pack fallback.
                            extra = (np.prod(x.shape) * 4 + 63) // 64 * 64
                            self.assertLessEqual(p.workspace_bytes, old.workspace_bytes + extra)
                            self.assertGreaterEqual(p.workspace_bytes, old.workspace_bytes)
                            for emitter, symbol in ((VectorCEmitter, 'svtbl_s32'),
                                                    (VectorLLVMEmitter, 'llvm.aarch64.sve.tbl')):
                                text = emitter().emit(p)
                                self.assertEqual(symbol in text, size >= lanes)

    def test_floating_and_short_integer_sources_unchanged(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        for dtype, size in (('i32', 15), ('i8', 7), ('f32', 65), ('f16', 65), ('bf16', 65)):
            k = Kernel('unchanged', input_tensor('x', (3, size), dtype).cumsum(reverse=True, exclusive=True))
            current = lower_sve(k, schedule, target)
            with patch.object(SVEReductionLowerer, 'vector_scan', SVEReductionLowerer.scalar_scan):
                old = lower_sve(k, schedule, target)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(current), emitter().emit(old))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled SVE job required')
class NativeIntegerScanTests(unittest.TestCase):
    setUpClass = classmethod(test_scan.NativeScanTests.setUpClass.__func__)
    tearDownClass = classmethod(test_scan.NativeScanTests.tearDownClass.__func__)
    check = test_scan.NativeScanTests.check

    def test_all_modes_integer_types_tails_and_overflow(self):
        lanes = self.target.sve_bits // 32
        for dtype, storage in (('i8', 'i1'), ('u8', 'u1'), ('i32', 'i4')):
            for size in (lanes - 1, lanes, lanes + 1, 2 * lanes - 1, 3 * lanes + 3):
                rng = np.random.default_rng(size)
                info = np.iinfo(storage)
                values = rng.integers(info.min, info.max, (2, 3, size), endpoint=True, dtype=storage)
                for exclusive in (False, True):
                    for reverse in (False, True):
                        with self.subTest(dtype=dtype, size=size, exclusive=exclusive, reverse=reverse):
                            self.check(values, dtype, 2, exclusive, reverse, engine='sve')

    def test_strides_broadcast_producers_nested_and_multioutput(self):
        n = 3 * (self.target.sve_bits // 32) + 1
        backing = np.arange(7 * n * 2, dtype='i4').reshape(7, 2 * n)
        views = (backing[::-1, ::2], backing[:, ::-2],
                 np.broadcast_to(np.arange(n, dtype='i4'), (7, n)))
        for values in views:
            for exclusive in (False, True):
                for reverse in (False, True):
                    self.check(values, 'i32', 1, exclusive, reverse, engine='sve')
        x = input_tensor('x', (7, n), 'i32')
        first = (x * 3 + 1).cumsum(reverse=True)
        k = Kernel('nested_integer', (first.cumsum(exclusive=True), first.cast('f32').sum(1), first.T))
        schedule = Schedule(matrix_engine='sve', tile=(2, self.target.sve_bits // 32, 1), workspace_reuse=True)
        for backend in ('llvm', 'c'):
            exe = self.compiler.build(k, schedule=schedule, backend=backend)
            for values in views:
                prefix = reference(values * 3 + 1, 1, reverse=True)
                expected = (reference(prefix, 1, exclusive=True), prefix.astype('f4').sum(1), prefix.T)
                for actual, wanted in zip(exe(x=values), expected): np.testing.assert_array_equal(actual, wanted)

    def test_parallel_aot_replay_changed_inputs_no_compiler(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        shape = (9, 3 * self.target.sve_bits // 32 + 3)
        values = np.arange(np.prod(shape), dtype='i4').reshape(shape)
        x = input_tensor('x', shape, 'i32')
        k = Kernel('parallel_integer_scan', (x + 1).cumsum(exclusive=True, reverse=True) * 2)
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                schedule = Schedule(matrix_engine='sve', tile=(2, self.target.sve_bits // 32, 1),
                                    threads=2, task_rows=4, workspace_reuse=True)
                exe = self.compiler.build(k, schedule=schedule, backend=backend, pool=pool)
                bundle = export_bundle(exe, self.root / ('integer-aot-' + backend))
                with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT must not compile')):
                    loaded = OperatorBundle(bundle).load(pool=pool)
                    calls = (exe.prepare_launch(x=values), loaded.prepare_launch(x=values))
                    for factor in (1, -3, 7):
                        values *= factor
                        wanted = reference(values + 1, 1, exclusive=True, reverse=True) * 2
                        for call in calls: np.testing.assert_array_equal(call()[0], wanted)


if __name__ == '__main__': unittest.main()
