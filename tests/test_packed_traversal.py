from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, bfloat16_dtype, block_scaled_matmul, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter


def target(bits=512):
    return Target('aarch64-linux-gnu', features=('sme', 'sve', 'sve2', 'sme-i8i32',
                  'sme-f16f32', 'sme-b16f32'), sme_bits=bits)


def make_kernel(m, n, k, dtype, grouped=False, epilogue=False):
    a, b = input_tensor('a', (m, k), dtype), input_tensor('b', (k, n), dtype)
    if grouped:
        sa = input_tensor('sa', ((m + 6) // 7, (k + 6) // 7))
        sb = input_tensor('sb', ((k + 6) // 7, (n + 10) // 11))
        value = block_scaled_matmul(a, b, sa, sb, block=(7, 11, 7))
    else:
        value = a @ b
    if epilogue:
        if dtype == 'i8' and not grouped: value = value.cast('f32')
        value = value + input_tensor('bias', (n,))
    return Kernel('packed_traversal_' + dtype, value)


def schedule_for(dtype, tiles=4, lanes=16, paired=False):
    return Schedule(matrix_engine='sme', tile=(lanes, tiles * lanes, 32),
                    pair_scale_groups=paired,
                    **({'bf16_mode': 'sme-standard'} if dtype == 'bf16' else {}))


def parallel_schedule(dtype, lanes, grouped):
    return replace(schedule_for(dtype, 2, lanes, grouped), threads=2,
                   task_rows=21 if grouped else 17)


class PackedTraversalLoweringTests(unittest.TestCase):
    def test_parallel_dependency_alignment(self):
        from aks.partition import partition
        for dtype, grouped in (('i8', False), ('f16', False), ('bf16', False), ('i8', True)):
            kernel = make_kernel(49, 65, 19, dtype, grouped, True)
            for order in ('row-major', 'column-major'):
                schedule = replace(parallel_schedule(dtype, 16, grouped), tile_order=order)
                plan = partition(kernel, schedule)
                self.assertEqual(plan.alignment, 7 if grouped else 1)
                self.assertEqual([(task.start, task.stop) for task in plan.tasks],
                                 [(0, 21), (21, 42), (42, 49)] if grouped else
                                 [(0, 17), (17, 34), (34, 49)])
                serial = replace(schedule, threads=1, task_rows=0)
                for task in plan.tasks:
                    lower_sme(task.kernel, serial, target())
                if grouped:
                    with self.assertRaisesRegex(ValueError, 'dependency alignment 7'):
                        partition(kernel, replace(schedule, task_rows=17))

    def test_only_output_loops_change(self):
        for bits in (128, 256, 512, 1024, 2048):
            for dtype, grouped, paired in (('i8', False, False), ('f16', False, False),
                    ('bf16', False, False), ('i8', True, False), ('i8', True, True)):
                kernel = make_kernel(33, 129, 35, dtype, grouped, epilogue=True)
                for tiles in range(1, 3 if paired else 5):
                    schedule = schedule_for(dtype, tiles, bits // 32, paired)
                    row = lower_sme(kernel, schedule, target(bits))
                    col = lower_sme(kernel, replace(schedule, tile_order='column-major'), target(bits))
                    self.assertEqual(row.setup, col.setup)
                    self.assertEqual(row.workspace_bytes, col.workspace_bytes)
                    outer_row, outer_col = row.body[0], col.body[0]
                    self.assertEqual(outer_col.attrs, outer_row.body[-1].attrs)
                    self.assertEqual(outer_col.body[0].attrs, outer_row.attrs)
                    self.assertEqual(outer_col.body[0].body, outer_row.body[:-1] + outer_row.body[-1].body)
                    for emitter in (ArmCEmitter, ArmLLVMEmitter):
                        self.assertNotIn('cblas', emitter().emit(col))

    def test_default_row_and_empty_contract(self):
        for dtype in ('i8', 'f16', 'bf16'):
            schedule = schedule_for(dtype)
            kernel = make_kernel(17, 65, 19, dtype)
            for emitter in (ArmCEmitter, ArmLLVMEmitter):
                self.assertEqual(emitter().emit(lower_sme(kernel, schedule, target())),
                    emitter().emit(lower_sme(kernel, replace(schedule, tile_order='row-major'), target())))
            for shape in ((0, 65, 19), (17, 0, 19)):
                program = lower_sme(make_kernel(*shape, dtype),
                                    replace(schedule, tile_order='column-major'), target())
                self.assertEqual(program.body, [])
                self.assertEqual(program.workspace_bytes, 0)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'requires scheduled SME with BF16 dtype provider')
class PackedTraversalNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'packed-traversal'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.lanes = Target.host().sme_bits // 32

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def inputs(self, shape, dtype, grouped=False, epilogue=False):
        m, n, k = shape
        storage = {'i8': np.int8, 'f16': np.float16, 'bf16': bfloat16_dtype()}[dtype]
        rng = np.random.default_rng(92731)
        values = dict(a=rng.integers(-4, 5, (m, k)).astype(storage),
                      b=rng.integers(-4, 5, (k, n)).astype(storage))
        if grouped:
            values.update(sa=(rng.integers(-4, 5, ((m + 6) // 7, (k + 6) // 7)) / 16).astype('f4'),
                          sb=(rng.integers(-4, 5, ((k + 6) // 7, (n + 10) // 11)) / 32).astype('f4'))
        if epilogue: values['bias'] = (rng.integers(-8, 9, n) / 16).astype('f4')
        return values

    def check(self, kernel, values, schedule, reference=True):
        original = {name: value.copy() for name, value in values.items()}
        expected = kernel.interpret(**values)[0] if reference else None
        m, n = kernel.outputs[0].shape
        dtype = 'i4' if kernel.outputs[0].dtype.value == 'i32' else 'f4'
        for backend in ('llvm', 'c'):
            outputs, packing = [], []
            for order in ('row-major', 'column-major'):
                exe = self.compiler.build(kernel, backend=backend, schedule=replace(schedule, tile_order=order))
                owner = np.full(exe.workspace_bytes + 128, 165, 'u1')
                storage = np.full(m * n + 32, 12345, dtype)
                output = storage[16:-16].reshape(m, n)
                exe(**values, outputs=(output,), workspace=owner[64:-64])
                np.testing.assert_array_equal(owner[:64], 165)
                np.testing.assert_array_equal(owner[-64:], 165)
                np.testing.assert_array_equal(storage[:16], 12345)
                np.testing.assert_array_equal(storage[-16:], 12345)
                for name, value in values.items():
                    self.assertEqual(value.tobytes(), original[name].tobytes())
                outputs.append(output.copy())
                if not any(node.op == 'block_scaled_matmul' for node in kernel.nodes):
                    packing.append(owner[64:-64].copy())
                if expected is not None: np.testing.assert_array_equal(output, expected)
            np.testing.assert_array_equal(outputs[0].view('u4'), outputs[1].view('u4'))
            if packing: np.testing.assert_array_equal(*packing)

    def test_types_views_scales_and_epilogues(self):
        shape = (33, 129, 35)
        for dtype, grouped, paired in (('i8', False, False), ('f16', False, False),
                ('bf16', False, False), ('i8', True, False), ('i8', True, True)):
            values = self.inputs(shape, dtype, grouped, True)
            kernel = make_kernel(*shape, dtype, grouped, True)
            schedule = schedule_for(dtype, 2, self.lanes, paired)
            for a, b in ((values['a'], values['b']), (values['a'].T.copy().T, values['b'].T.copy().T),
                         (values['a'][:, ::-1], values['b'][::-1])):
                self.check(kernel, dict(values, a=a, b=b), schedule)

    def test_tile_counts_and_empty_reductions(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for tiles in range(1, 5):
                shape = (17, 65, 9)
                self.check(make_kernel(*shape, dtype), self.inputs(shape, dtype),
                           schedule_for(dtype, tiles, self.lanes))
            for shape in ((17, 65, 0), (0, 65, 9), (17, 0, 9)):
                self.check(make_kernel(*shape, dtype), self.inputs(shape, dtype), schedule_for(dtype, 2, self.lanes))

    def test_bfloat_raw_bits_keep_accumulation_order(self):
        rng = np.random.default_rng(92732)
        storage = bfloat16_dtype()
        values = dict(a=rng.integers(0, 65536, (17, 19), dtype='u2').view(storage),
                      b=rng.integers(0, 65536, (19, 65), dtype='u2').view(storage))
        self.check(make_kernel(17, 65, 19, 'bf16'), values,
                   schedule_for('bf16', 2, self.lanes), reference=False)

    def test_parallel_replay_and_compiler_free_bundle(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        shape = (49, 65, 19)
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='compact'), compiler=self.compiler) as pool:
            for dtype, grouped in (('i8', False), ('f16', False), ('bf16', False), ('i8', True)):
                values = self.inputs(shape, dtype, grouped, True)
                kernel = make_kernel(*shape, dtype, grouped, True)
                row = parallel_schedule(dtype, self.lanes, grouped)
                for backend in ('llvm', 'c'):
                    reference = self.compiler.build(kernel, backend=backend, schedule=row, pool=pool).prepare_launch(**values)
                    exe = self.compiler.build(kernel, backend=backend,
                        schedule=replace(row, tile_order='column-major'), pool=pool)
                    prepared = exe.prepare_launch(**values)
                    path = self.root / ('bundle-' + dtype + '-' + str(grouped) + '-' + backend)
                    export_bundle(exe, path)
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                        loaded = OperatorBundle(path).load(pool=pool)
                        self.assertEqual(loaded.schedule.tile_order, 'column-major')
                        replay = loaded.prepare_launch(**values)
                        for value in (1, -2):
                            values['a'].fill(value)
                            expected = reference()[0].copy()
                            np.testing.assert_array_equal(prepared()[0].view('u4'), expected.view('u4'))
                            np.testing.assert_array_equal(replay()[0].view('u4'), expected.view('u4'))
                            np.testing.assert_array_equal(expected, kernel.interpret(**values)[0])

    def test_protected_boundary(self):
        if os.environ.get('AKS_PACKED_TRAVERSAL_CHILD') != '1':
            result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(Path(__file__).parent),
                '-p', 'test_packed_traversal.py', '-k', 'test_protected_boundary', '-v'], capture_output=True, text=True,
                env=dict(os.environ, AKS_PACKED_TRAVERSAL_CHILD='1'), timeout=240)
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / 'protected.log').write_text(result.stdout + result.stderr)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotIn('skipped', result.stderr)
            return
        import ctypes
        import mmap
        libc = ctypes.CDLL(None)
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        for dtype, storage in (('i8', np.int8), ('f16', np.float16), ('bf16', bfloat16_dtype())):
            regions, values = [], {}
            try:
                for name, shape in (('a', (17, 9)), ('b', (9, 33))):
                    page = mmap.PAGESIZE
                    region = mmap.mmap(-1, 2 * page)
                    regions.append(region)
                    base = np.ndarray((2 * page,), 'u1', buffer=region)
                    value = np.ndarray(shape, storage, buffer=region,
                                       offset=page - int(np.prod(shape)) * np.dtype(storage).itemsize)
                    value.fill(1)
                    values[name] = value
                    self.assertEqual(libc.mprotect(base.ctypes.data + page, page, 0), 0)
                self.check(make_kernel(17, 33, 9, dtype), values, schedule_for(dtype, 1, self.lanes))
            finally:
                values.clear()
                for region in regions: region.close()


if __name__ == '__main__': unittest.main()
