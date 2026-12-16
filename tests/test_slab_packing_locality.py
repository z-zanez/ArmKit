from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from tests.test_packed_traversal import make_kernel, schedule_for, target


def unchanged(lowerer, body):
    return body


class SlabPackingTests(unittest.TestCase):
    def test_other_layouts_and_panel_paths_are_unchanged(self):
        for dtype in ('i8', 'f16', 'bf16'):
            kernel = make_kernel(48, 80, 132, dtype)
            schedules = [schedule_for(dtype)]
            if dtype != 'i8':
                schedules.append(replace(schedule_for(dtype), panel_columns=64))
            for schedule in schedules:
                with patch('aks.packing_tiles.slab_contiguous_words', unchanged):
                    old = lower_sme(kernel, schedule, target())
                new = lower_sme(kernel, schedule, target())
                for emitter in (ArmCEmitter, ArmLLVMEmitter):
                    self.assertEqual(emitter().emit(old), emitter().emit(new))

    @patch('aks.cache_locality.private_l2_bytes', return_value=786432)
    def test_tail_regions_keep_unique_definitions_and_compute(self, _cache):
        for bits in (128, 512, 2048):
            lanes = bits//32
            for dtype in ('i8', 'f16', 'bf16'):
                groups = 786432//3//(2*lanes*4) + 1
                k = groups * (4 if dtype == 'i8' else 2)
                kernel = make_kernel(lanes*3, lanes*5, k, dtype, epilogue=True)
                for layout in ('panel-major', 'tile-interleaved'):
                    schedule = replace(schedule_for(dtype, lanes=lanes),
                        cache_block=(lanes*2, lanes*8, 64), packed_layout=layout)
                    with patch('aks.packing_tiles.slab_contiguous_words', unchanged):
                        old = lower_sme(kernel, schedule, target(bits))
                    new = lower_sme(kernel, schedule, target(bits))
                    validate_preparations(new)
                    self.assertEqual(new.body, old.body)
                    self.assertEqual(new.workspace_bytes, old.workspace_bytes)
                    self.assertEqual([p.layout for p in new.preparations], [p.layout for p in old.preparations])
                    if lanes % (16 if dtype == 'i8' else 8) == 0:
                        self.assertNotEqual(new.setup, old.setup)
                    else:
                        self.assertEqual(new.setup, old.setup)
                    names = set()
                    def visit(block):
                        for ins in block:
                            definitions = ([ins.result] if ins.result is not None else [])
                            if 'iv' in ins.attrs:
                                definitions.append(ins.attrs['iv'])
                            for value in definitions:
                                self.assertNotIn(value.name, names)
                                names.add(value.name)
                            visit(ins.body)
                    visit(new.setup)
                    for emitter in (ArmCEmitter, ArmLLVMEmitter):
                        emitter().emit(new)

    def test_small_or_unknown_working_sets_keep_previous_code(self):
        kernel = make_kernel(48, 80, 2048, 'bf16')
        schedule = replace(schedule_for('bf16'), cache_block=(32, 128, 64))
        with patch('aks.packing_tiles.slab_contiguous_words', unchanged):
            old = lower_sme(kernel, schedule, target())
        for cache in (None, 786432):
            with patch('aks.cache_locality.private_l2_bytes', return_value=cache):
                new = lower_sme(kernel, schedule, target())
            for emitter in (ArmCEmitter, ArmLLVMEmitter):
                self.assertEqual(emitter().emit(old), emitter().emit(new))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME')
class SlabPackingNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_packed_layout import PackedLayoutNativeTests
        PackedLayoutNativeTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_fused_epilogue_shared_packing_and_aot_replay(self):
        from aks import CpuTopology, bfloat16_dtype, export_bundle, OperatorBundle
        from aks.cache_locality import private_l2_bytes
        from aks.pool import NativePool
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='single-numa'), compiler=self.compiler) as pool:
            cache = private_l2_bytes(pool.target)
            self.assertIsNotNone(cache, 'native locality test needs reported private L2')
            for dtype in ('i8', 'f16', 'bf16'):
                groups = cache//3//(2*self.lanes*4) + 1
                k = groups * (4 if dtype == 'i8' else 2)
                kernel = make_kernel(64, 160, k, dtype, epilogue=True)
                schedule = replace(schedule_for(dtype), threads=2, shared_packing=True,
                    task_shape=(32, 80), cache_block=(32, 128, 64), packed_layout='tile-interleaved')
                for backend in ('c', 'llvm'):
                    exe = self.compiler.build(kernel, schedule=schedule, backend=backend, pool=pool)
                    path = self.root/('slab-locality-'+dtype+'-'+backend)
                    export_bundle(exe, path)
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                        loaded = OperatorBundle(path).load(pool=pool)
                        storage = {'i8': np.int8, 'f16': np.float16, 'bf16': bfloat16_dtype()}[dtype]
                        rng = np.random.default_rng(7354)
                        values = dict(a=rng.integers(-4, 5, (64, k)).astype(storage),
                            b=rng.integers(-4, 5, (k, 160)).astype(storage), bias=np.ones(160, 'f4'))
                        call = loaded.prepare_launch(**values)
                        for replay in range(2):
                            if replay: values['a'] *= -1
                            np.testing.assert_array_equal(call()[0], kernel.interpret(**values)[0])


if __name__ == '__main__':
    unittest.main()
