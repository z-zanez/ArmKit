from dataclasses import replace
import operator
import os
import unittest

import numpy as np

from aks import Schedule
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Value
from aks.preparation import validate_preparations
from tests.test_packed_traversal import make_kernel, schedule_for, target
from tests.test_packed_layout import panel_order


def trace_outputs(program):
    """Track ordered products through ZA spills independently of code generation."""
    values, packed, scratch, outputs = {}, {}, {}, {}
    za = {tile: {} for tile in range(4)}
    lanes = dict(program.preparations[0].layout)['lanes']
    for region in program.preparations[:2]:
        layout = dict(region.layout)
        panels = (region.operand.shape[layout['axis']] + lanes - 1) // lanes
        step = layout['cache_k'] // layout['group_width']
        sequence = [(p, first + g) for first in range(0, layout['groups'], step)
                    for p, g in panel_order(panels, min(step, layout['groups'] - first), layout.get('tile_panels', 1))]
        for i, pg in enumerate(sequence): packed[region.buffer + i * lanes * 4] = pg
    binary = dict(add=operator.add, sub=operator.sub, mul=operator.mul, idiv=operator.floordiv,
                  rem=operator.mod, lt=operator.lt, gt=operator.gt, eq=operator.eq)

    def value(v): return values[v.name] if isinstance(v, Value) else v

    def visit(block):
        for ins in block:
            op = ins.op
            if op == 'for':
                for i in range(value(ins.attrs['extent'])):
                    values[ins.attrs['iv'].name] = i
                    visit(ins.body)
                continue
            if op == 'reduce_group':
                carried = [value(v) for v in ins.attrs['initials']]
                for i in range(value(ins.attrs['extent'])):
                    values[ins.attrs['iv'].name] = i
                    values.update((v.name, x) for v, x in zip(ins.attrs['accs'], carried))
                    visit(ins.body)
                    carried = [value(v) for v in ins.args]
                values.update((v.name, x) for v, x in zip(ins.attrs['results'], carried))
                continue
            args = [value(a) for a in ins.args]
            if op == 'if':
                if args[0]: visit(ins.body)
            elif op == 'arm_za_zero':
                for tile in za: za[tile] = {r: () for r in range(lanes)}
            elif op.startswith('arm_mopa_'):
                a, b = args[2:]
                if a is None or b is None: continue
                if a[1] != b[1]: raise AssertionError('mismatched K group')
                for r in range(min(lanes, args[0])):
                    za[ins.attrs['tile']][r] += ((a[0], b[0], a[1]),)
            elif op.startswith('arm_za_write'):
                za[ins.attrs['tile']][args[1]] = args[2]
            elif op.startswith('arm_workspace_store'):
                scratch[args[1]] = args[2]
            elif op in ('arm_store', 'arm_store_i32'):
                if args[1] in outputs: raise AssertionError('output stored more than once')
                outputs[args[1]] = args[2]
            elif ins.result is not None:
                if op == 'constant': result = ins.attrs['value']
                elif op in binary: result = binary[op](*args)
                elif op == 'select': result = args[1] if args[0] else args[2]
                elif op in ('arm_predicate_halfs', 'arm_predicate_bytes'):
                    result = args[0] // dict(program.preparations[0].layout)['group_width']
                elif op == 'arm_predicate_words': result = args[0]
                elif op in ('arm_load_f16', 'arm_load_bf16', 'arm_load_i8'):
                    result = packed[args[1]] if args[0] else None
                elif op.startswith('arm_za_read'): result = za[ins.attrs['tile']][args[1]]
                elif op.startswith('arm_workspace_load'): result = scratch[args[1]]
                else: raise AssertionError(op)
                values[ins.result.name] = result
    visit(program.body)
    return outputs


class CacheBlockTests(unittest.TestCase):
    def test_pipelined_slabs_preserve_exact_group_order(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for k in (1, 7, 31, 32, 35, 65):
                kernel = make_kernel(33, 67, k, dtype)
                base = replace(schedule_for(dtype), cache_block=(32, 128, 32),
                               packed_layout='tile-interleaved')
                expected = trace_outputs(lower_sme(kernel, base, target()))
                for unroll, ahead in ((4, 0), (4, 3), (8, 3)):
                    for pipeline in (False, True):
                        program = lower_sme(kernel, replace(base, reduction_unroll=unroll,
                                            load_ahead=ahead, k_pipeline=pipeline), target())
                        self.assertEqual(trace_outputs(program), expected)

    def test_work_counts_include_continuation_traffic(self):
        from aks.work_profile import _compute_work
        k = make_kernel(17, 65, 65, 'bf16')
        s = replace(schedule_for('bf16'), cache_block=(32, 128, 32))
        work = _compute_work(k, s, target())
        self.assertEqual(work['partial_sum_bytes'], 17 * 65 * 4 * 2 * 2)
        self.assertEqual(work['za_row_exports'], 17 * 5 * 3)
        self.assertEqual(work['za_zeroes'], 2 * 2 * 3)
        self.assertEqual(work['sme_outer_products'], 2 * 2 * 4 * 33)
        self.assertEqual(work['output_vector_stores'], 17 * 5)

    def test_contract(self):
        self.assertNotIn('cache_block', Schedule().to_dict())
        s = Schedule(matrix_engine='sme', cache_block=(64, 128, 64), threads=2)
        self.assertEqual(s, Schedule(**s.to_dict()))
        self.assertEqual(s.child_schedule().cache_block, s.cache_block)
        for bad in ((1, 2), (1, 2, 0), (True, 2, 4), None):
            with self.assertRaises(ValueError): Schedule(matrix_engine='sme', cache_block=bad)
        with self.assertRaises(ValueError): Schedule(cache_block=(32, 64, 64))
        with self.assertRaises(NotImplementedError):
            lower_sme(make_kernel(16, 64, 65, 'f32'), s.child_schedule(), target())
        with self.assertRaises(ValueError):
            lower_sme(make_kernel(16, 64, 65, 'i8'), replace(schedule_for('i8'), cache_block=(17, 64, 64)), target())

    def test_per_output_k_order_and_scratch_bounds(self):
        for bits in (128, 512):
            lanes = bits // 32
            for dtype in ('i8', 'f16', 'bf16'):
                for mr, nr in ((1, 4), (2, 2), (4, 1)):
                    for order in ('row-major', 'column-major'):
                        for layout in ('panel-major', 'tile-interleaved'):
                            for k in (1, 35, 65):
                                shape = (lanes * 4 + 1, lanes * 4 + 1, k)
                                s = replace(schedule_for(dtype, mr * nr, lanes), tile=(lanes * mr, lanes * nr, 32),
                                    cache_block=(lanes * mr * 2, lanes * nr * 2, 32), tile_order=order, packed_layout=layout,
                                    workspace_reuse=True)
                                p = lower_sme(make_kernel(*shape, dtype), s, target(bits))
                                validate_preparations(p)
                                actual = trace_outputs(p)
                                groups = (k + (2 if dtype != 'i8' else 4) - 1) // (2 if dtype != 'i8' else 4)
                                expected = {row * shape[1] + col: tuple((row // lanes, col // lanes, g) for g in range(groups))
                                            for row in range(shape[0]) for col in range(0, shape[1], lanes)}
                                self.assertEqual(actual, expected)
                                if k > 32:
                                    self.assertEqual(p.allocations[-1][1], s.cache_block[0] * s.cache_block[1] * 4)

    def test_emit_and_zero_dimensions(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for shape in ((17, 65, 35), (17, 65, 0), (0, 65, 35), (17, 0, 35)):
                s = replace(schedule_for(dtype), cache_block=(32, 128, 32))
                p = lower_sme(make_kernel(*shape, dtype, epilogue=True), s, target())
                for emitter in (ArmCEmitter, ArmLLVMEmitter):
                    code = emitter().emit(p)
                    self.assertNotIn('cblas', code)
                    if all(shape): self.assertIn('write', code)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME')
class CacheBlockNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_packed_layout import PackedLayoutNativeTests
        PackedLayoutNativeTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_carried_slabs_preserve_tails_guards_and_replay(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        for dtype in ('i8', 'f16', 'bf16'):
            for shape in ((33, 67, 65), (17, 19, 7), (17, 65, 32)):
                values = PackedTraversalNativeTests.inputs(self, shape, dtype)
                values = {name: v.T.copy().T[:, ::-1] for name, v in values.items()}
                kernel = make_kernel(*shape, dtype)
                base = replace(schedule_for(dtype), cache_block=(32, 128, 32),
                               packed_layout='tile-interleaved')
                for backend in ('llvm', 'c'):
                    reference = self.compiler.build(kernel, schedule=base, backend=backend)
                    for ahead in (0, 3):
                        exe = self.compiler.build(kernel, backend=backend, schedule=replace(base,
                            reduction_unroll=4, load_ahead=ahead, k_pipeline=True))
                        work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                        for replay in range(2):
                            if replay: values['a'] *= -1
                            expected = reference(**values)[0]
                            actual = exe(**values, workspace=work[64:-64])[0]
                            np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))
                            np.testing.assert_array_equal(work[:64], 165)
                            np.testing.assert_array_equal(work[-64:], 165)

    def test_pipelined_slabs_and_masked_tails(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        for dtype in ('i8', 'f16', 'bf16'):
            for shape in ((33, 67, 65), (17, 19, 7)):
                values = PackedTraversalNativeTests.inputs(self, shape, dtype)
                kernel = make_kernel(*shape, dtype)
                base = replace(schedule_for(dtype), cache_block=(32, 128, 32),
                               packed_layout='tile-interleaved')
                for backend in ('llvm', 'c'):
                    expected = self.compiler.build(kernel, schedule=base, backend=backend)(**values)[0]
                    for unroll, ahead in ((4, 3), (8, 3)):
                        exe = self.compiler.build(kernel, backend=backend,
                            schedule=replace(base, reduction_unroll=unroll, load_ahead=ahead))
                        work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                        actual = exe(**values, workspace=work[64:-64])[0]
                        np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))
                        np.testing.assert_array_equal(work[:64], 165)
                        np.testing.assert_array_equal(work[-64:], 165)

    def test_ordered_continuation_and_epilogue(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        for dtype in ('i8', 'f16', 'bf16'):
            for shape in ((33, 67, 65), (17, 65, 0), (1, 1, 1)):
                inputs = PackedTraversalNativeTests.inputs(self, shape, dtype, False, True)
                kernel = make_kernel(*shape, dtype, epilogue=True)
                for backend in ('llvm', 'c'):
                    base = replace(schedule_for(dtype, 4, self.lanes), tile=(self.lanes * 2, self.lanes * 2, 32))
                    reference = self.compiler.build(kernel, schedule=base, backend=backend)(**inputs)[0]
                    for layout, order in (('panel-major', 'row-major'), ('tile-interleaved', 'column-major')):
                        schedule = replace(base, cache_block=(self.lanes * 4, self.lanes * 4, 32),
                                           packed_layout=layout, tile_order=order, workspace_reuse=True)
                        exe = self.compiler.build(kernel, schedule=schedule, backend=backend)
                        work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                        owner = np.full(shape[0] * shape[1] + 32, 12345, 'f4')
                        out = owner[16:-16].reshape(shape[:2])
                        exe(**inputs, outputs=(out,), workspace=work[64:-64])
                        np.testing.assert_array_equal(out.view('u4'), reference.view('u4'))
                        np.testing.assert_array_equal(work[:64], 165)
                        np.testing.assert_array_equal(work[-64:], 165)
                        np.testing.assert_array_equal(owner[:16], 12345)
                        np.testing.assert_array_equal(owner[-16:], 12345)

    def test_bfloat_special_values_and_strides(self):
        from aks import bfloat16_dtype
        from tests.test_bfloat16_sme import reference
        rng = np.random.default_rng(732)
        a = rng.integers(0, 65536, (17, 65), dtype='u2').view(bfloat16_dtype()).T.copy().T[:, ::-1]
        b = rng.integers(0, 65536, (65, 67), dtype='u2').view(bfloat16_dtype()).T.copy().T[:, ::-1]
        expected = reference(a, b)
        for backend in ('llvm', 'c'):
            for mr, nr in ((1, 4), (2, 2), (4, 1)):
                s = replace(schedule_for('bf16', 4, self.lanes), tile=(mr * self.lanes, nr * self.lanes, 32),
                            cache_block=(mr * self.lanes * 2, nr * self.lanes * 2, 32))
                exe = self.compiler.build(make_kernel(17, 67, 65, 'bf16'), schedule=s, backend=backend)
                actual = exe(a=a, b=b)[0]
                np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))

    def test_shared_packing_and_compiler_free_aot(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        from tests.test_packed_traversal import PackedTraversalNativeTests
        from unittest.mock import patch
        shape = (49, 97, 65)
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='compact'), compiler=self.compiler) as pool:
            for dtype in ('i8', 'bf16'):
                values = PackedTraversalNativeTests.inputs(self, shape, dtype)
                kernel = make_kernel(*shape, dtype)
                schedule = replace(schedule_for(dtype, 4, self.lanes), threads=2, shared_packing=True,
                    task_shape=(32, 64), cache_block=(32, 128, 32), packed_layout='tile-interleaved')
                for backend in ('llvm', 'c'):
                    exe = self.compiler.build(kernel, backend=backend, schedule=schedule, pool=pool)
                    path = self.root / ('cache-aot-' + dtype + '-' + backend)
                    export_bundle(exe, path)
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                        loaded = OperatorBundle(path).load(pool=pool)
                        self.assertEqual(loaded.schedule.cache_block, (32, 128, 32))
                        replay = loaded.prepare_launch(**values)
                        for value in (1, -2):
                            values['a'].fill(value)
                            np.testing.assert_array_equal(replay()[0], kernel.interpret(**values)[0])


if __name__ == '__main__': unittest.main()
