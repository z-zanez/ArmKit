from dataclasses import replace
import importlib.util
import operator
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction
from aks.preparation import validate_preparations
from aks.sme_integer import SMEInt8Lowerer
from aks.sme_outline import stream_regions
from aks.sme_panel import pack_outer_loop
from tests.test_packed_traversal import make_kernel, schedule_for, target


class PanelTests(unittest.TestCase):
    def test_contract_and_work(self):
        from aks.execution_profile import _streamed_preparation
        from aks.work_profile import _compute_work
        self.assertNotIn('panel_columns', Schedule().to_dict())
        s = replace(schedule_for('bf16'), panel_columns=128, threads=2)
        self.assertEqual(s, Schedule(**s.to_dict()))
        self.assertEqual(s.child_schedule().panel_columns, 128)
        for opts in (dict(panel_columns=True), dict(panel_columns=-1), dict(panel_columns=128),
                     dict(matrix_engine='sme', panel_columns=128, outline_tiles=True)):
            with self.assertRaises(ValueError): Schedule(**opts)
        k = make_kernel(512, 512, 256, 'bf16')
        s = s.child_schedule()
        p = lower_sme(k, s, target())
        self.assertEqual(p.workspace_bytes, (512 + 128) * 256 * 2)
        self.assertEqual(_compute_work(k, s, target()), _compute_work(k, replace(s, panel_columns=0), target()))
        info = _streamed_preparation(k, s, target())['streamed_preparation']
        self.assertEqual(info, dict(operand='rhs', capacity_bytes=65536, packed_bytes_per_call=262144, streaming_regions=4))
        with self.assertRaises(ValueError): lower_sme(k, replace(s, panel_columns=33), target())
        with self.assertRaises(NotImplementedError): lower_sme(make_kernel(17, 65, 35, 'f32'), s, target())

    def test_packing_ranges_cover_once(self):
        l = SMEInt8Lowerer(make_kernel(17, 257, 35, 'i8'), replace(schedule_for('i8'), panel_columns=64), target())
        binary = dict(add=operator.add, sub=operator.sub, mul=operator.mul, idiv=operator.floordiv,
                      lt=operator.lt, gt=operator.gt)
        for start, stop, step in ((0, 272, 16), (0, 256, 8), (256, 272, 1), (0, 257, 1), (12, 252, 4)):
            iv = l.value('i64')
            body = pack_outer_loop(l, iv, start, stop, step, [Instruction('observe', args=(iv,))])
            observed, env = [], {}
            def walk(block):
                for ins in block:
                    if ins.op == 'for':
                        for i in range(env[ins.attrs['extent']]):
                            env[ins.attrs['iv']] = i
                            walk(ins.body)
                    elif ins.op == 'observe': observed.append(env[ins.args[0]])
                    elif ins.op == 'constant': env[ins.result] = ins.attrs['value']
                    elif ins.op == 'select': env[ins.result] = env[ins.args[1] if env[ins.args[0]] else ins.args[2]]
                    else: env[ins.result] = binary[ins.op](*(env[a] for a in ins.args))
            for origin in range(0, 272, 64):
                env[l.panel_origin] = origin
                walk(body)
            self.assertEqual(observed, list(range((stop - start) // step)))

    def test_types_layouts_and_closed_regions(self):
        for bits in (128, 512):
            lanes = bits // 32
            for dtype, grouped in (('i8', False), ('f16', False), ('bf16', False), ('i8', True)):
                for shape in ((17, 257, 35), (17, 65, 0), (0, 65, 35), (17, 0, 35)):
                    for layout in ('panel-major', 'tile-interleaved'):
                        kernel = make_kernel(*shape, dtype, grouped, True)
                        kernel = Kernel('panel_scalar', kernel.outputs[0] * input_tensor('alpha', ()))
                        s = replace(schedule_for(dtype, 2, lanes, grouped), panel_columns=lanes * 4,
                                    packed_layout=layout, workspace_reuse=True, output_layout='strided')
                        program = lower_sme(kernel, s, target(bits))
                        validate_preparations(program)
                        count, tail = divmod(shape[1], s.panel_columns)
                        spans = ([s.panel_columns] if count else []) + ([tail] if tail else [])
                        if not shape[0]: spans = []
                        regions = stream_regions(program)
                        self.assertEqual([r.body[0].attrs['value'] for r in regions], spans)
                        self.assertFalse(any(dict(r.layout).get('kind') == 'sme-words' and
                                             dict(r.layout)['axis'] == 1 for r in program.preparations))
                        for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(program)

    def test_fixed_local_panel_bounds(self):
        for n in (32, 128, 256, 257, 288):
            for order in ('row-major', 'column-major'):
                s = replace(schedule_for('bf16'), tile=(32, 32, 32), panel_columns=128, tile_order=order)
                program = lower_sme(make_kernel(64, n, 64, 'bf16'), s, target())
                for region in stream_regions(program):
                    span = region.body[0].attrs['value']
                    loop = region.body[-1]
                    self.assertEqual(loop.op, 'for')
                    if order == 'row-major': loop = loop.body[-1]
                    self.assertEqual(loop.attrs['extent'], (span + 31) // 32)
                    def walk(block):
                        for ins in block:
                            yield ins
                            yield from walk(ins.body)
                    # Packed panel-major addresses no longer wrap global columns.
                    self.assertFalse(any(i.op == 'rem' for i in walk(region.body)))
                    self.assertEqual(len(region.args), 1)

    def test_shared_full_and_tail_relocation(self):
        from aks.shared_launch import lower_shared
        from aks.preparation_lowering import emit_preparation_stage
        for dtype, grouped in (('i8', False), ('bf16', False), ('i8', True)):
            s = replace(schedule_for(dtype, 2, 16, grouped), threads=2, shared_packing=True,
                        task_shape=(28, 99) if grouped else (32, 96), panel_columns=64, workspace_reuse=True)
            stages = lower_shared(make_kernel(49, 129, 65, dtype, grouped), s, target())
            for stage in stages.producers + stages.consumers:
                refs = stage.program.workspace_references
                self.assertEqual(len(refs), len({r[0] for r in refs}))
                for backend in ('c', 'llvm'): emit_preparation_stage(stage, backend)

    def test_raw_reduction_has_one_k_stream(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for tile in ((16, 64, 32), (32, 32, 32)):
                s = replace(schedule_for(dtype), tile=tile, panel_columns=128)
                p = lower_sme(make_kernel(33, 129, 66, dtype), s, target())
                depths = []
                def walk(block, depth=0):
                    for ins in block:
                        if ins.op.startswith('arm_mopa_'): depths.append(depth)
                        walk(ins.body, depth + int(ins.op == 'for'))
                for region in stream_regions(p): walk(region.body)
                self.assertTrue(depths)
                self.assertEqual(set(depths), {3})  # M, N and the single K stream.


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'requires scheduled SME with BF16 dtype provider')
class PanelNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_packed_layout import PackedLayoutNativeTests
        PackedLayoutNativeTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_types_tails_strides_and_epilogues(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        for dtype, grouped in (('i8', False), ('f16', False), ('bf16', False), ('i8', True)):
            for shape in ((33, 129, 35), (32, 128, 32), (17, 65, 0), (1, 1, 1)):
                values = PackedTraversalNativeTests.inputs(self, shape, dtype, grouped, True)
                kernel = make_kernel(*shape, dtype, grouped, True)
                kernel = Kernel('panel_scalar', kernel.outputs[0] * input_tensor('alpha', ()))
                values['alpha'] = np.array(0.75, 'f4')
                for backend in ('llvm', 'c'):
                    for layout in ('panel-major', 'tile-interleaved'):
                        s = replace(schedule_for(dtype, 2, self.lanes, grouped), panel_columns=self.lanes * 4,
                                    packed_layout=layout, workspace_reuse=True, output_layout='strided')
                        exe = self.compiler.build(kernel, backend=backend, schedule=s)
                        for transpose in (False, True):
                            inputs = {n: v.T.copy().T[:, ::-1] if transpose and v.ndim == 2 else v for n, v in values.items()}
                            expected = kernel.interpret(**inputs)[0]
                            backing = np.full((shape[0] * 2 + 2, shape[1] * 2 + 2), 12345, 'f4')
                            out = backing[1:-1:2, 1:-1:2][:, ::-1]
                            work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                            exe(**inputs, outputs=(out,), workspace=work[64:-64])
                            np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
                            np.testing.assert_array_equal(backing[::2], 12345)
                            np.testing.assert_array_equal(backing[:, ::2], 12345)
                            np.testing.assert_array_equal(work[:64], 165)
                            np.testing.assert_array_equal(work[-64:], 165)

    def test_bfloat_bits_and_fpcr(self):
        import ctypes
        from aks import bfloat16_dtype
        from tests.test_bfloat16_sme import reference
        rng = np.random.default_rng(78132)
        a = rng.integers(0, 65536, (33, 64), dtype='u2').view(bfloat16_dtype())
        b = rng.integers(0, 65536, (64, 160), dtype='u2').view(bfloat16_dtype())
        ctl = ctypes.CDLL(os.environ['AKS_BFLOAT_SME_CONTROL'])
        ctl.aks_read_fpcr.restype = ctypes.c_uint64
        ctl.aks_write_fpcr.argtypes = [ctypes.c_uint64]
        ctl.aks_write_fpcr.restype = ctypes.c_uint64
        for backend in ('llvm', 'c'):
            s = replace(schedule_for('bf16', 4, self.lanes), panel_columns=self.lanes * 4,
                        tile=(self.lanes * 2, self.lanes * 2, 32), tile_order='column-major',
                        reduction_unroll=2, load_ahead=1, packed_layout='tile-interleaved')
            exe = self.compiler.build(make_kernel(33, 160, 64, 'bf16'), backend=backend, schedule=s)
            for transpose in (False, True):
                right = b.T.copy().T if transpose else b
                np.testing.assert_array_equal(exe(a=a, b=right)[0].view('u4'), reference(a, right).view('u4'))
            call = exe.prepare(a=a, b=b)
            saved = ctl.aks_read_fpcr()
            try:
                setting = ctl.aks_write_fpcr(saved | 8194)
                call()
                self.assertEqual(ctl.aks_read_fpcr(), setting)
            finally: ctl.aks_write_fpcr(saved)

    def test_shared_preparation_and_aot(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        shape = (49, 129, 65)
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='compact'), compiler=self.compiler) as pool:
            for dtype in ('i8', 'bf16'):
                values = PackedTraversalNativeTests.inputs(self, shape, dtype)
                kernel = make_kernel(*shape, dtype)
                s = replace(schedule_for(dtype, 4, self.lanes), threads=2, shared_packing=True, task_shape=(32, 96),
                            tile=(self.lanes * 2, self.lanes * 2, 32), panel_columns=self.lanes * 4)
                for backend in ('llvm', 'c'):
                    exe = self.compiler.build(kernel, backend=backend, schedule=s, pool=pool)
                    path = self.root / ('panel-aot-' + dtype + '-' + backend)
                    export_bundle(exe, path)
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                        loaded = OperatorBundle(path).load(pool=pool)
                        self.assertEqual(loaded.schedule.panel_columns, self.lanes * 4)
                        call = loaded.prepare_launch(**values)
                        for value in (1, -2):
                            values['a'].fill(value)
                            values['b'].fill(value + 3)
                            np.testing.assert_array_equal(call()[0], kernel.interpret(**values)[0])


if __name__ == '__main__': unittest.main()
