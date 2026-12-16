from dataclasses import replace
import importlib.util
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction, Value
from aks.preparation import validate_preparations
from aks.sme_outline import tile_regions
from tests.test_packed_traversal import make_kernel, schedule_for, target as packed_target


def target(bits=512):
    result = packed_target(bits)
    return replace(result, features=result.features + ('sme-f32f32',))


class OutlineTests(unittest.TestCase):
    def test_llvm_helpers_share_validation_only_within_one_emission(self):
        from aks.atomic_memory import validate_program

        kernel = make_kernel(17, 65, 35, 'f32')
        schedule = replace(schedule_for('f32', 2, 16, False), outline_tiles=True)
        emitter = ArmLLVMEmitter()
        program = emitter.prepare_program(lower_sme(kernel, schedule, target()))
        with patch('aks.atomic_memory.validate_program', wraps=validate_program) as check:
            source = emitter.emit_prepared(program)
            self.assertIn('define internal void @aks_sme_tile_', source)
            self.assertEqual(check.call_count, 1)
            invalid = replace(program, setup=[Instruction('atomic_load'), *program.setup])
            with self.assertRaisesRegex(ValueError, 'cannot be hoisted'):
                emitter.emit_prepared(invalid)
            self.assertEqual(check.call_count, 2)

    def test_single_accumulator_reduction_scope(self):
        from types import SimpleNamespace
        from aks.sme_outline import stream_regions
        initial, acc, result, update = (Value(n, 'vf32') for n in ('initial','acc','result','update'))
        iv = Value('iv', 'i64')
        reduction = Instruction('reduce', result, (update,),
            attrs={'iv':iv,'extent':16,'acc':acc,'initial':initial},
            body=[Instruction('arm_add', update, (acc, initial))])
        region = Instruction('arm_stream', body=[
            Instruction('constant', initial, attrs={'value':0}), reduction])
        program = SimpleNamespace(setup=[], body=[region])
        self.assertEqual(stream_regions(program), [region])
        reduction.body[0] = replace(reduction.body[0], args=(acc, Value('missing','vf32')))
        with self.assertRaisesRegex(ValueError, 'unbound'):
            stream_regions(program)
        reduction.body[0] = replace(reduction.body[0], args=(acc, initial))
        region.body.append(Instruction('arm_add', Value('escape','vf32'), (iv, initial)))
        with self.assertRaisesRegex(ValueError, 'unbound'):
            stream_regions(program)

    def test_schedule_contract(self):
        self.assertNotIn('outline_tiles', Schedule().to_dict())
        s = Schedule(matrix_engine='sme', outline_tiles=True, threads=2)
        self.assertEqual(s, Schedule(**s.to_dict()))
        self.assertTrue(s.child_schedule().outline_tiles)
        for options in (dict(outline_tiles=1), dict(outline_tiles=True),
                        dict(matrix_engine='sme', outline_tiles=True, cache_block=(32, 64, 64))):
            with self.assertRaises(ValueError): Schedule(**options)

    def test_regions_and_layouts(self):
        for dtype, grouped in (('f32', False), ('i8', False), ('f16', False), ('bf16', False), ('i8', True)):
            for bits in (128, 512):
                for order in ('row-major', 'column-major'):
                    for group in ((), (2, 3)):
                        for k in (0, 35):
                            kernel = make_kernel(17, 65, k, dtype, grouped, True)
                            kernel = Kernel('outline_scalar', kernel.outputs[0] * input_tensor('alpha', ()))
                            base = replace(schedule_for(dtype, 2, bits // 32, grouped), tile_order=order, tile_group=group,
                                           workspace_reuse=True, output_layout='strided')
                            plain = lower_sme(kernel, base, target(bits))
                            outlined = lower_sme(kernel, replace(base, outline_tiles=True), target(bits))
                            validate_preparations(outlined)
                            self.assertEqual(plain.setup, outlined.setup)
                            self.assertEqual(plain.workspace_bytes, outlined.workspace_bytes)
                            self.assertEqual(len(tile_regions(outlined)), 1)
                            for emitter in (ArmCEmitter, ArmLLVMEmitter):
                                code = emitter().emit(outlined)
                                self.assertIn('aks_sme_tile_0', code)
                                self.assertIn('inout', code)
                                self.assertNotIn('aks_sme_tile_0', emitter().emit(plain))

    def test_rectangular_tiles_and_empty_outputs(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for shape in ((0, 65, 35), (17, 0, 35), (33, 65, 35)):
                for grid in ((2, 2), (4, 1)):
                    s = replace(schedule_for(dtype), outline_tiles=True, tile=(16 * grid[0], 16 * grid[1], 32),
                                packed_layout='tile-interleaved', reduction_unroll=4, load_ahead=1)
                    p = lower_sme(make_kernel(*shape, dtype), s, target())
                    self.assertEqual(len(tile_regions(p)), int(bool(shape[0] and shape[1])))
                    for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(p)

    def test_reject_unbound_vector_and_nested_regions(self):
        p = lower_sme(make_kernel(17, 65, 35, 'bf16'), replace(schedule_for('bf16'), outline_tiles=True), target())
        region = tile_regions(p)[0]
        region.body.insert(0, Instruction('arm_store', args=(Value('missing', 'vf32'),)))
        with self.assertRaisesRegex(ValueError, 'unbound'): ArmLLVMEmitter().emit(p)
        region.body[0] = Instruction('arm_tile')
        with self.assertRaisesRegex(ValueError, 'nested'): ArmCEmitter().emit(p)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'requires scheduled SME with BF16 dtype provider')
class OutlineNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_packed_layout import PackedLayoutNativeTests
        PackedLayoutNativeTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_full_k_tails_epilogues_and_strided_outputs(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        for dtype, grouped in (('f32', False), ('i8', False), ('f16', False), ('bf16', False), ('i8', True)):
            for shape in ((33, 67, 35), (17, 65, 0), (1, 1, 1)):
                values = PackedTraversalNativeTests.inputs(self, shape, 'f16' if dtype == 'f32' else dtype, grouped, True)
                if dtype == 'f32': values = {n: v.astype('f4') for n, v in values.items()}
                values['alpha'] = np.array(0.75, 'f4')
                kernel = make_kernel(*shape, dtype, grouped, True)
                kernel = Kernel('outline_scalar', kernel.outputs[0] * input_tensor('alpha', ()))
                for backend in ('llvm', 'c'):
                    base = schedule_for(dtype, 2, self.lanes, grouped)
                    reference = self.compiler.build(kernel, schedule=base, backend=backend)(**values)[0]
                    s = replace(base, outline_tiles=True, workspace_reuse=True, output_layout='strided',
                                tile_order='column-major', tile_group=(2, 2))
                    exe = self.compiler.build(kernel, schedule=s, backend=backend)
                    owner = np.full((shape[0] * 2 + 2, shape[1] * 2 + 2), 12345, 'f4')
                    out = owner[1:-1:2, 1:-1:2][:, ::-1]
                    work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                    exe(**values, outputs=(out,), workspace=work[64:-64])
                    np.testing.assert_array_equal(out.view('u4'), reference.view('u4'))
                    np.testing.assert_array_equal(work[:64], 165)
                    np.testing.assert_array_equal(work[-64:], 165)
                    np.testing.assert_array_equal(owner[::2], 12345)
                    np.testing.assert_array_equal(owner[:, ::2], 12345)

    def test_bfloat_special_encodings(self):
        from aks import bfloat16_dtype
        from tests.test_bfloat16_sme import reference
        rng = np.random.default_rng(98231)
        a = rng.integers(0, 65536, (33, 65), dtype='u2').view(bfloat16_dtype())[:, ::-1]
        b = rng.integers(0, 65536, (65, 67), dtype='u2').view(bfloat16_dtype())[:, ::-1]
        expected = reference(a, b)
        for backend in ('llvm', 'c'):
            for mr, nr in ((1, 4), (2, 2), (4, 1)):
                s = replace(schedule_for('bf16', 4, self.lanes), outline_tiles=True,
                            tile=(mr * self.lanes, nr * self.lanes, 32))
                actual = self.compiler.build(make_kernel(33, 67, 65, 'bf16'), backend=backend, schedule=s)(a=a, b=b)[0]
                np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))

    def test_shared_preparation_and_aot(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        shape = (49, 97, 65)
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='compact'), compiler=self.compiler) as pool:
            for dtype in ('i8', 'bf16'):
                values = PackedTraversalNativeTests.inputs(self, shape, dtype)
                kernel = make_kernel(*shape, dtype)
                s = replace(schedule_for(dtype, 4, self.lanes), threads=2, shared_packing=True,
                            task_shape=(32, 64), tile=(self.lanes * 2, self.lanes * 2, 32),
                            outline_tiles=True, packed_layout='tile-interleaved')
                for backend in ('llvm', 'c'):
                    exe = self.compiler.build(kernel, backend=backend, schedule=s, pool=pool)
                    path = self.root / ('outline-aot-' + dtype + '-' + backend)
                    export_bundle(exe, path)
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                        loaded = OperatorBundle(path).load(pool=pool)
                        self.assertTrue(loaded.schedule.outline_tiles)
                        replay = loaded.prepare_launch(**values)
                        for v in (1, -2):
                            values['a'].fill(v)
                            np.testing.assert_array_equal(replay()[0], kernel.interpret(**values)[0])


if __name__ == '__main__': unittest.main()
