"""Packed SME products use the same source control flow and workspace owner."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, cond, for_loop, input_tensor, plan_schedules, while_loop
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from test_auto_schedule import TARGET, offline_compiler
from test_region_sme import walk


def graph_for(dtype, kind='for', k=7):
    batch = (2,) if kind == 'batched' else ()
    a = input_tensor('a', (*batch, 5, k), dtype)
    b = input_tensor('b', (k, 9), dtype)
    initial = input_tensor('initial', (*batch, 5, 9), 'i32' if dtype == 'i8' else 'f32')
    count = input_tensor('count', (), 'i32')
    update = lambda value, left, right: value + left @ right
    if kind == 'conditional':
        value = cond(count > 0, update, lambda value, left, right: value,
                     captures=(initial, a, b))
    elif kind == 'while':
        value, _ = while_loop(lambda value, i, left, right: i > 0, (initial, count),
            lambda value, i, left, right: (update(value, left, right), i - 1), captures=(a, b))
    else:
        value = for_loop(count, initial, lambda i, value, left, right: update(value, left, right),
                         captures=(a, b))
    return Kernel('packed_region_' + dtype + '_' + kind, value)


def schedule_for(dtype, **kwargs):
    return Schedule(matrix_engine='sme', bf16_mode='sme-standard' if dtype == 'bf16' else 'strict',
                    workspace_reuse=True, state_rotation=True, **kwargs)


class PackedRegionTests(unittest.TestCase):
    def test_emission_all_precisions_control_flow_lengths(self):
        from llvmlite import binding
        for dtype in ('i8', 'f16', 'bf16'):
            for kind in ('for', 'while', 'conditional', 'batched'):
                for sve, sme in ((128, 512), (512, 128), (512, 512)):
                    with self.subTest(dtype=dtype, kind=kind, sve=sve, sme=sme):
                        target = replace(TARGET, sve_bits=sve, sme_bits=sme)
                        program = lower_sme(graph_for(dtype, kind),
                            schedule_for(dtype, tile=(sme // 32, sme // 16, 32)), target)
                        operations = [i.op for i in walk(program.body)]
                        self.assertIn('arm_mopa_' + dtype, operations)
                        for stream in (i for i in walk(program.body) if i.op == 'arm_stream'):
                            self.assertFalse(any(i.op in {'arm_gather', 'reference_vector_read'}
                                                 for i in walk(stream.body)))
                        source = ArmLLVMEmitter().emit(program)
                        binding.parse_assembly(source).verify()
                        c = ArmCEmitter().emit(program)
                        self.assertIn('aks_sme_panel_', c)
                        if dtype == 'bf16':
                            self.assertIn('aks_bfloat_round(svbool_t pg, svfloat32_t value) __arm_streaming_compatible', c)
                            self.assertIn('msr fpcr', source)
                            entry = source.split('define internal i32 @aks_sme_body')[0]
                            self.assertNotIn('msr fpcr', entry)
                            self.assertNotIn('msr fpcr', c.split('int aks_kernel(')[1])
                            self.assertNotIn('fpcr, %0\n', c)

    def test_empty_k_and_zero_output(self):
        from llvmlite import binding
        for dtype in ('i8', 'f16', 'bf16'):
            program = lower_sme(graph_for(dtype, k=0), schedule_for(dtype), TARGET)
            binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    def test_capabilities_and_strict_bfloat(self):
        compiler = offline_compiler()
        for dtype, feature in (('i8', 'sme-i8i32'), ('f16', 'sme-f16f32'), ('bf16', 'sme-b16f32')):
            graph = graph_for(dtype)
            for backend in ('c', 'llvm'):
                _, _, metadata = compiler._source(graph, backend, schedule_for(dtype), TARGET)
                self.assertEqual(metadata['target']['features'], ['sme', 'sve', 'sve2', feature])
                target = replace(TARGET, features=tuple(f for f in TARGET.features if f != feature))
                with self.assertRaises(ValueError):
                    lower_sme(graph, schedule_for(dtype), target)
        with self.assertRaisesRegex(ValueError, 'explicit'):
            lower_sme(graph_for('bf16'), Schedule(matrix_engine='sme'), TARGET)
        from aks.auto_schedule import _default_schedule
        for dtype in ('i8', 'f16', 'bf16'):
            schedule = _default_schedule(graph_for(dtype), compiler=compiler, target=TARGET, backend='llvm')
            self.assertEqual(schedule.matrix_engine, 'sme')
            self.assertEqual(schedule.bf16_mode, 'sme-standard' if dtype == 'bf16' else 'strict')
        plan = plan_schedules(graph_for('bf16'), compiler=compiler, target=TARGET, bf16_mode='sme-standard')
        self.assertTrue(any(c.schedule.matrix_engine == 'sme' for c in plan.configurations))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativePackedRegionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'region-sme-packed'
        cls.root.mkdir(parents=True, exist_ok=False)
        cls.compiler = Compiler(cache_dir=cls.root / 'cache')

    def test_precisions_control_flow_tails_empty_and_export(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        rng = np.random.default_rng(221)
        for dtype in ('i8', 'f16', 'bf16'):
            for kind, k in (('for', 7), ('while', 3), ('conditional', 7), ('batched', 7), ('for', 0)):
                graph = graph_for(dtype, kind, k)
                for backend in ('c', 'llvm'):
                    with self.subTest(dtype=dtype, kind=kind, k=k, backend=backend):
                        exe = self.compiler.build(graph, backend=backend, schedule=schedule_for(dtype))
                        shape = (2, 5, k) if kind == 'batched' else (5, k)
                        # Binary fractions are exact in all input formats and BFDotAdd.
                        a = rng.integers(-3, 4, shape).astype('i1' if dtype == 'i8' else 'f4')
                        b = rng.integers(-3, 4, (k, 9)).astype(a.dtype)
                        if dtype != 'i8':
                            a, b = a / 4, b / 4
                            if dtype == 'f16':
                                a, b = a.astype('f2'), b.astype('f2')
                        output_shape = (*shape[:-1], 9)
                        initial = rng.integers(-2, 3, output_shape).astype('i4' if dtype == 'i8' else 'f4')
                        workspace = np.full(exe.workspace_bytes + 128, 165, 'u1')
                        entries = [exe]
                        if kind == 'batched':
                            path = self.root / ('bundle-' + dtype + '-' + backend)
                            export_bundle(exe, path)
                            with patch.object(Compiler, 'build', side_effect=AssertionError('AOT recompiled')):
                                entries.append(OperatorBundle(path).load())
                        for entry in entries:
                            for count in (-1, 0, 1, 3):
                                wanted = initial.copy()
                                steps = int(count > 0) if kind == 'conditional' else max(count, 0)
                                term = a.astype(initial.dtype) @ b.astype(initial.dtype)
                                for _ in range(steps):
                                    wanted += term
                                if dtype == 'bf16':
                                    from aks.bfloat16 import as_bfloat16
                                    inputs = dict(a=as_bfloat16(a), b=as_bfloat16(b))
                                else:
                                    inputs = dict(a=a, b=b)
                                got, = entry(**inputs, initial=initial, count=np.array(count, 'i4'),
                                             workspace=workspace[64:-64])
                                np.testing.assert_array_equal(got, wanted)
                                np.testing.assert_array_equal(workspace[:64], 165)
                                np.testing.assert_array_equal(workspace[-64:], 165)
                                a = (-a).copy()

    def test_source_k_loop_repacking(self):
        from aks import kernel
        from aks.bfloat16 import as_bfloat16
        from aks.source_memory import buffer_input
        from test_region_sme import tiled_product
        rng = np.random.default_rng(222)
        for dtype in ('i8', 'f16', 'bf16'):
            output_dtype = 'i32' if dtype == 'i8' else 'f32'
            graph = kernel(tiled_product).trace(buffer_input('a', (13, 19), dtype),
                buffer_input('b', (19, 29), dtype), buffer_input('destination', (13, 29), output_dtype),
                input_tensor('initial', (16, 32), output_dtype), input_tensor('count', (), 'i32'))
            for backend in ('c', 'llvm'):
                exe = self.compiler.build(graph, backend=backend, schedule=schedule_for(dtype))
                a = rng.integers(-3, 4, (13, 19)).astype('i1' if dtype == 'i8' else 'f4')
                b = rng.integers(-3, 4, (19, 29)).astype(a.dtype)
                if dtype != 'i8':
                    convert = as_bfloat16 if dtype == 'bf16' else lambda v: v.astype('f2')
                    a, b = convert(a / 4), convert(b / 4)
                initial = np.zeros((16, 32), 'i4' if dtype == 'i8' else 'f4')
                owner = np.full(13 * 29 + 32, 12345, initial.dtype)
                destination = owner[16:-16].reshape(13, 29)
                workspace = np.full(exe.workspace_bytes + 128, 165, 'u1')
                for count in (0, 1, 3):
                    wanted = initial.copy()
                    stop = min(19, count * 8)
                    wanted[:13, :29] = a[:, :stop].astype(initial.dtype) @ b[:stop].astype(initial.dtype)
                    got, = exe(a=a, b=b, initial=initial, destination=destination,
                        count=np.array(count, 'i4'), workspace=workspace[64:-64])
                    np.testing.assert_array_equal(got, wanted)
                    np.testing.assert_array_equal(destination, wanted[:13, :29])
                    np.testing.assert_array_equal(owner[:16], 12345)
                    np.testing.assert_array_equal(owner[-16:], 12345)
                    np.testing.assert_array_equal(workspace[:64], 165)
                    np.testing.assert_array_equal(workspace[-64:], 165)


if __name__ == '__main__':
    unittest.main()
