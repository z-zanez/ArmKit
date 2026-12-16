"""Automatic structured operand pipelining and explicit schedule contracts."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import BlockPolicy, Kernel, Schedule, for_loop, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.region_pipeline import eligible
from aks.region_sme import RegionSMELowerer
from test_auto_schedule import TARGET, offline_compiler
from test_compact_epilogue import chain, schedule


def integer_graph(rows, width):
    x = input_tensor('x', (rows, width), 'i32')
    w = input_tensor('w', (width, width), 'i8')
    count = input_tensor('count', (), 'i32')
    return Kernel('integer_loop', for_loop(count, x,
        lambda i, state, weight: state.cast('i8') @ weight, captures=(w,)))


def pipelined(config):
    return replace(config, k_pipeline=True, reduction_unroll=4, load_ahead=1)


def source_recurrence(initial, weight, count):
    state = initial
    for i in range(count):
        state = state.cast('f16') @ weight
    return state


class RegionPipelineTests(unittest.TestCase):
    def test_default_selection_and_explicit_policy(self):
        from aks.auto_schedule import _default_schedule
        for dtype in ('i8', 'f16', 'bf16'):
            graph = integer_graph(33, 129) if dtype == 'i8' else chain(dtype, 33, 129)
            for backend in ('c', 'llvm'):
                config = _default_schedule(graph, compiler=offline_compiler(), target=TARGET, backend=backend)
                report = offline_compiler().plan(graph, schedule=config, target=TARGET, backend=backend)
                choices = [c for r in report['lowered_regions']['regions'] for c in r['matrices']]
                self.assertTrue(any(c['pipeline_depth'] > 1 for c in choices))
                self.assertTrue(all(c['operand_vectors'] <= 20 for c in choices))
            driver = RegionSMELowerer(graph, schedule(dtype), TARGET)
            for node in graph.semantic_nodes:
                if node.op == 'matmul':
                    self.assertFalse(driver.product_schedule(node).k_pipeline)
            with self.assertRaisesRegex(NotImplementedError, 'require k_pipeline'):
                lower_sme(graph, replace(schedule(dtype), reduction_unroll=4), TARGET)

    def test_fallback_source_and_resident_accumulators(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for rows, width in ((7, 129), (32, 7), (32, 64), (33, 65)):
                graph = integer_graph(rows, width) if dtype == 'i8' else chain(dtype, rows, width)
                plain = lower_sme(graph, schedule(dtype), TARGET)
                candidate = lower_sme(graph, pipelined(schedule(dtype)), TARGET)
                for emitter in (ArmCEmitter, ArmLLVMEmitter):
                    self.assertEqual(emitter().emit(plain), emitter().emit(candidate))
            graph = integer_graph(16, 128) if dtype == 'i8' else chain(dtype, 16, 128)
            driver = RegionSMELowerer(graph, pipelined(schedule(dtype)), TARGET)
            node = next(n for n in graph.semantic_nodes if n.op == 'matmul')
            self.assertTrue(driver.product_schedule(node).k_pipeline)
            driver.resident_matrices[node] = object()
            self.assertFalse(driver.product_schedule(node).k_pipeline)
            self.assertFalse(eligible(node, replace(schedule(dtype), tile=(64, 64, 32)), TARGET))

    def test_default_rotating_bank_budget(self):
        from aks.block_planner import plan
        for bits in (128, 512, 2048):
            target = replace(TARGET, sve_bits=bits, sme_bits=bits)
            lanes = bits // 32
            for dtype in ('i8', 'f16', 'bf16'):
                width = max(128, 4 * lanes)
                graph = integer_graph(4 * lanes, width) if dtype == 'i8' else chain(dtype, 4 * lanes, width)
                for rows, columns in ((1, 4), (2, 2), (4, 1), (4, 4)):
                    base = replace(schedule(dtype), tile=(rows * lanes, columns * lanes, 32))
                    selected = plan(graph, base, target)
                    for region in selected.regions:
                        for choice in region.matrices:
                            self.assertLessEqual(choice.operand_vectors, 20)
                            self.assertLessEqual(choice.za_bytes, selected.resources.za_bytes)

    def test_same_lowering_as_measured_candidate(self):
        from llvmlite import binding

        def measured(driver, node):
            base = driver.matrix_schedule
            if node in driver.resident_matrices:
                lanes = driver.target.sme_bits // 32
                rows, columns = (((s + lanes - 1) // lanes) * lanes for s in node.shape)
                return replace(base, tile=(rows, columns, base.tile[2]))
            group = {'i8': 4, 'f16': 2, 'bf16': 2}.get(node.args[0].dtype.value)
            lanes = driver.target.sme_bits // 32
            if (group is not None and node.args[0].shape[-1] >= 8 * group
                    and min(node.shape[-2:]) >= lanes
                    and base.tile[0] // lanes + base.tile[1] // lanes <= 5):
                return pipelined(base)
            return base

        for dtype in ('i8', 'f16', 'bf16'):
            for rows, width in ((64, 256), (128, 512), (32, 1024)):
                graph = integer_graph(rows, width) if dtype == 'i8' else chain(dtype, rows, width)
                with patch.object(RegionSMELowerer, 'product_schedule', measured):
                    expected = lower_sme(graph, schedule(dtype), TARGET)
                result = lower_sme(graph, pipelined(schedule(dtype)), TARGET)
                for emitter in (ArmCEmitter, ArmLLVMEmitter):
                    self.assertEqual(emitter().emit(result), emitter().emit(expected))
                binding.parse_assembly(ArmLLVMEmitter().emit(result)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeRegionPipelineTests(unittest.TestCase):
    def test_batched_default_banks_preserve_explicit_pipeline(self):
        import numpy as np
        from aks import Target, bfloat16_dtype
        from aks.auto_schedule import _default_schedule
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'region-pipeline-batched-banks'
        compiler, target = Compiler(cache_dir=root / 'cache'), Target.host()
        rng = np.random.default_rng(26102633)
        for backend in ('c', 'llvm'):
            for dtype in ('i8', 'f16', 'bf16'):
                integer = dtype == 'i8'
                storage = 'i1' if integer else ('f2' if dtype == 'f16' else bfloat16_dtype())
                state_type = 'i4' if integer else 'f4'
                x = input_tensor('x', (4, 16, 129), 'i32' if integer else 'f32')
                w = input_tensor('w', (1, 129, 129), dtype)
                count = input_tensor('count', (), 'i32')
                graph = Kernel('banked_batched_recurrence', for_loop(count, x,
                    lambda i, state, weight: state.cast(dtype) @ weight, captures=(w,)))
                selected = _default_schedule(graph, compiler=compiler, target=target, backend=backend)
                self.assertIsNotNone(selected._block_policy)
                arrays = dict(x=guarded_copy(rng.normal(0, 1 if integer else .05, x.shape).astype(state_type)[..., ::-1]),
                              w=guarded_copy(rng.normal(0, 1 if integer else .05, w.shape).astype(storage)),
                              count=guarded_copy(np.array(1, 'i4')))
                data = {key: value.array for key, value in arrays.items()}
                calls, outputs, guards = [], [], []
                for config in (replace(selected, _block_policy=BlockPolicy(pipeline=2)), selected):
                    exe = compiler.build(graph, backend=backend, schedule=config)
                    out = guarded_empty(x.shape, state_type)
                    ws = guarded_empty((exe.workspace_bytes,), 'u1')
                    calls.append(exe.prepare(**data, outputs=(out.array,), workspace=ws.array))
                    outputs.append(out.array); guards.extend((out, ws))
                for steps in (-1, 0, 1, 3):
                    data['count'][...] = steps; data['x'] *= -1
                    for call in calls:
                        call()
                    np.testing.assert_array_equal(outputs[0].view('u4'), outputs[1].view('u4'))
                    for guard in (*arrays.values(), *guards):
                        guard.check()

    def test_all_precisions_automatic_replay(self):
        import numpy as np
        from aks import bfloat16_dtype, export_bundle, OperatorBundle
        from aks.auto_schedule import _default_schedule
        from aks import Target
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'region-pipeline-precisions'
        compiler, target = Compiler(cache_dir=root / 'cache'), Target.host()
        rng = np.random.default_rng(25102544)
        for backend in ('c', 'llvm'):
            for dtype in ('i8', 'f16', 'bf16'):
                integer = dtype == 'i8'
                storage = 'i1' if integer else ('f2' if dtype == 'f16' else bfloat16_dtype())
                state_type = 'i4' if integer else 'f4'
                x = input_tensor('x', (33, 129), 'i32' if integer else 'f32')
                w = input_tensor('w', (129, 129), dtype)
                count = input_tensor('count', (), 'i32')
                graph = Kernel('pipeline_recurrence_' + dtype, for_loop(count, x,
                    lambda i, state, weight: state.cast(dtype) @ weight, captures=(w,)))
                selected = _default_schedule(graph, compiler=compiler, target=target, backend=backend)
                self.assertIsNotNone(selected._block_policy)
                base = replace(selected, _block_policy=BlockPolicy(pipeline=1))
                arrays = dict(x=guarded_copy(rng.normal(0, 1 if integer else .05, (33, 129)).astype(state_type)[:, ::-1]),
                              w=guarded_copy(rng.normal(0, 1 if integer else .05, (129, 129)).astype(storage)),
                              count=guarded_copy(np.array(0, 'i4')))
                values = {key: guard.array for key, guard in arrays.items()}
                calls, outputs, guards = [], [], []
                for config in (base, selected):
                    exe = compiler.build(graph, backend=backend, schedule=config)
                    if config.k_pipeline:
                        path = root / (backend + '-' + dtype)
                        export_bundle(exe, path)
                        with patch.object(Compiler, 'build', side_effect=AssertionError('AOT recompile')):
                            exe = OperatorBundle(path).load()
                    out = guarded_empty((33, 129), state_type)
                    ws = guarded_empty((exe.workspace_bytes,), 'u1')
                    calls.append(exe.prepare(**values, outputs=(out.array,), workspace=ws.array))
                    outputs.append(out.array)
                    guards.extend((out, ws))
                for steps in (-1, 0, 1, 3):
                    values['count'][...] = steps
                    values['x'] *= -1
                    for call in calls:
                        call()
                    np.testing.assert_array_equal(outputs[0].view('u4'), outputs[1].view('u4'))
                    expected = values['x'].astype('i8' if integer else 'f8')
                    for _ in range(steps):
                        expected = expected.astype(storage).astype('i8' if integer else 'f8') @ values['w'].astype('i8' if integer else 'f8')
                    np.testing.assert_allclose(outputs[1], expected, rtol=0 if integer else .01,
                                               atol=0 if integer else 3e-5)
                    for guard in (*arrays.values(), *guards):
                        guard.check()

    def test_default_jit_fresh_inputs_guards_and_aot(self):
        import numpy as np
        from aks import jit, load_function
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'region-pipeline'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(25102542)
        for backend in ('c', 'llvm'):
            initial = guarded_copy(rng.normal(0, .05, (33, 129)).astype('f4')[:, ::-1])
            weight = guarded_copy(rng.normal(0, .05, (129, 129)).astype('f2'))
            count = np.array(1, 'i4')
            with jit(source_recurrence, compiler=compiler, backend=backend) as fn:
                with fn.prepare(initial.array, weight.array, count) as call:
                    self.assertIsNotNone(call.compiled.schedule._block_policy)
                    location = root / ('aot-' + backend)
                    call.compiled.export(location)
                    with patch.object(Compiler, 'build', side_effect=AssertionError('AOT recompile')):
                        loaded = load_function(location)
                    ws = guarded_empty((call.compiled.workspace_bytes,), 'u1')
                    out = guarded_empty((33, 129), 'f4')
                    for steps in (-1, 0, 1, 3):
                        count[...] = steps
                        initial.array[...] = rng.normal(0, .05, (33, 129))
                        got = call()
                        with loaded.prepare(initial.array, weight.array, count,
                                            outputs=out.array, workspace=ws.array) as replay:
                            other = replay()
                        np.testing.assert_array_equal(got.view('u4'), other.view('u4'))
                        expected = initial.array.astype('f8')
                        for _ in range(steps):
                            expected = expected.astype('f2').astype('f8') @ weight.array.astype('f8')
                        np.testing.assert_allclose(other, expected, rtol=.01, atol=3e-5)
                        for guard in (initial, weight, ws, out):
                            guard.check()
                    loaded.close()


if __name__ == '__main__':
    unittest.main()
