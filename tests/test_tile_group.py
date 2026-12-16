from collections import Counter
from dataclasses import replace
import importlib.util
import operator
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Schedule
from aks.arm import ArmVectorLowerer, lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction, Value
from tests.test_packed_traversal import make_kernel, schedule_for, target as packed_target
from tests.test_packed_unroll import canonical_setup, matrix_trace


def target(bits=512):
    base = packed_target(bits)
    return replace(base, features=base.features + ('sme-f32f32',))


def output_order(shape, tile, group, order):
    lowerer = object.__new__(ArmVectorLowerer)
    lowerer.counter = 0
    lowerer.schedule = Schedule(matrix_engine='sme', tile=tile, tile_group=group, tile_order=order)
    im, jn = lowerer.value('i64'), lowerer.value('i64')
    body = lowerer.grouped_output_loops([], [Instruction('record', args=(im, jn))], im, jn, *shape)
    values, result = {}, []
    operators = dict(add=operator.add, sub=operator.sub, mul=operator.mul, lt=operator.lt)

    def value(v):
        return values[v.name] if isinstance(v, Value) else v

    def run(block):
        for ins in block:
            if ins.op == 'for':
                for i in range(value(ins.attrs['extent'])):
                    values[ins.attrs['iv'].name] = i
                    run(ins.body)
            elif ins.op == 'record':
                result.append(tuple(map(value, ins.args)))
            else:
                args = list(map(value, ins.args))
                if ins.op == 'constant': out = ins.attrs['value']
                elif ins.op == 'select': out = args[1] if args[0] else args[2]
                else: out = operators[ins.op](*args)
                values[ins.result.name] = out
    run(body)
    return result


def tile_traces(program):
    tiles = []
    for event in matrix_trace(program):
        if event == ('zero',): tiles.append([])
        else: tiles[-1].append(event)
    return Counter(tuple(tile) for tile in tiles)


class TileGroupTests(unittest.TestCase):
    def test_schedule_and_tuning(self):
        from aks import packed_gemm_candidates, schedule_candidates
        self.assertNotIn('tile_group', Schedule().to_dict())
        for group in ((1, 1), (2, 3), [4, 8]):
            schedule = Schedule(matrix_engine='sme', threads=2, tile_group=group)
            self.assertEqual(schedule.tile_group, tuple(group))
            self.assertEqual(Schedule(**schedule.to_dict()), schedule)
            self.assertEqual(schedule.child_schedule().tile_group, tuple(group))
        for group in (None, 2, (1,), (1, 2, 3), (0, 2), (-1, 2), (True, 2), (1.0, 2)):
            with self.assertRaises(ValueError): Schedule(matrix_engine='sme', tile_group=group)
        for engine in ('scalar', 'sve'):
            with self.assertRaises(ValueError): Schedule(matrix_engine=engine, tile_group=(2, 2))
        base = packed_gemm_candidates(target(), 'bf16', bf16_mode='sme-standard', za_tiles=(4,))
        choices = schedule_candidates(base, axes={'tile_group': ((), (2, 3), (4, 4))})
        self.assertEqual([c.schedule.tile_group for c in choices], [(), (2, 3), (4, 4)])

    def test_complete_order_and_partial_groups(self):
        for m, n in ((0, 5), (5, 0), (1, 1), (65, 257), (113, 385)):
            rows, cols = (m + 15) // 16, (n + 63) // 64
            for gm, gn in ((1, 1), (2, 3), (3, 2), (16, 16)):
                for order in ('row-major', 'column-major'):
                    expected = []
                    outer = [(i, j) for i in range(0, rows, gm) for j in range(0, cols, gn)]
                    if order == 'column-major': outer.sort(key=lambda x: (x[1], x[0]))
                    for i, j in outer:
                        region = [(r, c) for r in range(i, min(i + gm, rows))
                                  for c in range(j, min(j + gn, cols))]
                        if order == 'column-major': region.sort(key=lambda x: (x[1], x[0]))
                        expected.extend(region)
                    actual = output_order((m, n), (16, 64, 32), (gm, gn), order)
                    self.assertEqual(actual, expected)
                    self.assertEqual(len(set(actual)), rows * cols)

    def test_packed_traces_workspace_and_emitters(self):
        from aks.work_profile import _compute_work
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for dtype in ('i8', 'f16', 'bf16'):
                for mr, nr in ((1, 4), (2, 2)):
                    kernel = make_kernel(lanes * 5 + 1, lanes * 9 + 1, 35, dtype)
                    base = replace(schedule_for(dtype, 4, lanes), tile=(mr * lanes, nr * lanes, 32),
                                   reduction_unroll=2, load_ahead=1)
                    reference = lower_sme(kernel, base, target(bits))
                    for order in ('row-major', 'column-major'):
                        schedule = replace(base, tile_group=(2, 3), tile_order=order)
                        candidate = lower_sme(kernel, schedule, target(bits))
                        self.assertEqual(tile_traces(candidate), tile_traces(reference))
                        self.assertEqual(canonical_setup(candidate.setup), canonical_setup(reference.setup))
                        self.assertEqual(candidate.workspace_bytes, reference.workspace_bytes)
                        self.assertEqual(_compute_work(kernel, schedule, target(bits)),
                                         _compute_work(kernel, base, target(bits)))
                        for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(candidate)

    def test_fp32_grouped_and_empty_lowering(self):
        for dtype, grouped, paired in (('f32', False, False), ('i8', True, False), ('i8', True, True)):
            base = schedule_for(dtype, 2, paired=paired)
            for shape in ((65, 193, 35), (5, 7, 0), (0, 7, 5), (7, 0, 5)):
                kernel = make_kernel(*shape, dtype, grouped, epilogue=True)
                reference = lower_sme(kernel, base, target())
                for order in ('row-major', 'column-major'):
                    candidate = lower_sme(kernel, replace(base, tile_group=(2, 3), tile_order=order), target())
                    self.assertEqual(canonical_setup(candidate.setup), canonical_setup(reference.setup))
                    self.assertEqual(candidate.workspace_bytes, reference.workspace_bytes)
                    for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(candidate)
                    if 0 in shape[:2]: self.assertEqual(candidate.body, [])


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'requires scheduled SME and BF16 provider')
class TileGroupNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks import Target
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'tile-group'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.lanes = Target.host().sme_bits // 32

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check(self, shape, dtype, grouped=False, paired=False, raw=False, grid=False):
        from aks import bfloat16_dtype
        from tests.test_packed_traversal import PackedTraversalNativeTests
        from tests.test_bfloat16_sme import reference
        m, n, k = shape
        rng = np.random.default_rng(9501)
        if dtype == 'f32':
            values = dict(a=rng.integers(-4, 5, (m, k)).astype('f4'),
                          b=rng.integers(-4, 5, (k, n)).astype('f4'), bias=np.ones(n, 'f4'))
        else:
            values = PackedTraversalNativeTests.inputs(self, shape, dtype, grouped, not raw)
        if raw:
            values = {name: rng.integers(0, 65536, v.shape, dtype='u2').view(bfloat16_dtype())
                      for name, v in values.items()}
        values = {name: (v.T.copy().T[:, ::-1] if v.ndim == 2 else v) for name, v in values.items()}
        kernel = make_kernel(*shape, dtype, grouped, not raw)
        expected = reference(values['a'], values['b']) if raw else kernel.interpret(**values)[0]
        original = {name: v.tobytes() for name, v in values.items()}
        base = schedule_for(dtype, 2 if paired else 4, self.lanes, paired)
        if grid: base = replace(base, tile=(2 * self.lanes, 2 * self.lanes, 32), reduction_unroll=2, load_ahead=1)
        for backend in ('llvm', 'c'):
            for group, order in (((), 'row-major'), ((2, 3), 'row-major'), ((3, 2), 'column-major')):
                exe = self.compiler.build(kernel, backend=backend, schedule=replace(base, tile_group=group, tile_order=order))
                work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                owner = np.full(m * n + 32, 12345, 'f4')
                out = owner[16:-16].reshape(m, n)
                exe(**values, outputs=(out,), workspace=work[64:-64])
                np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
                np.testing.assert_array_equal(work[:64], 165)
                np.testing.assert_array_equal(work[-64:], 165)
                np.testing.assert_array_equal(owner[:16], 12345)
                np.testing.assert_array_equal(owner[-16:], 12345)
                self.assertEqual(original, {name: v.tobytes() for name, v in values.items()})

    def test_types_scales_tails_and_epilogues(self):
        shape = (self.lanes * 5 + 1, self.lanes * 9 + 1, 35)
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            self.check(shape, dtype)
        for paired in (False, True): self.check(shape, 'i8', grouped=True, paired=paired)
        for dtype in ('i8', 'f16', 'bf16'): self.check(shape, dtype, grid=True)

    def test_empty_and_raw_bfloat(self):
        for shape in ((0, 9, 3), (9, 0, 3), (5, 7, 0), (1, 1, 1)):
            self.check(shape, 'i8')
        self.check((self.lanes * 3 + 1, self.lanes * 5 + 1, 35), 'bf16', raw=True, grid=True)

    def test_parallel_aot_preserves_group(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        from unittest.mock import patch
        shape = (65, 145, 35)
        kernel = make_kernel(*shape, 'f32')
        values = dict(a=np.ones((65, 35), 'f4'), b=np.ones((35, 145), 'f4'))
        schedule = replace(schedule_for('f32', 4, self.lanes), threads=2, task_rows=33,
                           tile_group=(2, 3), tile_order='column-major')
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='compact'), compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                exe = self.compiler.build(kernel, backend=backend, schedule=schedule, pool=pool)
                path = self.root / ('aot-' + backend)
                export_bundle(exe, path)
                with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                    loaded = OperatorBundle(path).load(pool=pool)
                    self.assertEqual(loaded.schedule.tile_group, (2, 3))
                    prepared = loaded.prepare_launch(**values)
                    for number in (1, -2):
                        values['a'].fill(number)
                        np.testing.assert_array_equal(prepared()[0], number * 35)


if __name__ == '__main__': unittest.main()
