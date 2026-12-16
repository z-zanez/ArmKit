"""Invariant operand data can retain packing without retaining its effects."""
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, Kernel, Schedule, constant_table, for_loop, input_tensor, jit, kernel, load_block, store_block
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.loop_invariants import invariant_values
from aks.region_sme import snapshot_view
from aks.source_memory import buffer_input
from test_auto_schedule import TARGET
from test_region_sme import walk


def preceding(nodes, leaders, moving, materialized):
    invariant = invariant_values(nodes, leaders, moving)
    return frozenset(a for n in nodes if n.op == 'matmul'
        and n.args[0].dtype.value in {'i8', 'f16', 'bf16'}
        for a in n.args if a in invariant and snapshot_view(a, materialized))


def previous():
    return patch('aks.region_operands.invariant_snapshot_views', preceding)


def left_snapshot(a: Buffer, b: Buffer, out: Buffer, count):
    left = load_block(a, (0, 0), a.shape)
    value = constant_table((0.,)).broadcast_to(out.shape)
    for i in range(count):
        right = load_block(b, (0, 0), b.shape)
        value = value * .5 + (left @ right).cast('f32') * .125
    store_block(out, (0, 0), value)


def right_snapshot(a: Buffer, b: Buffer, out: Buffer, count):
    right = load_block(b, (0, 0), b.shape)
    value = constant_table((0.,)).broadcast_to(out.shape)
    for i in range(count):
        left = load_block(a, (0, 0), a.shape)
        value = value * .5 + (left @ right).cast('f32') * .125
    store_block(out, (0, 0), value)


def changing_reads(a: Buffer, b: Buffer, out: Buffer, count):
    value = constant_table((0.,)).broadcast_to(out.shape)
    for i in range(count):
        left = load_block(a, (0, 0), a.shape)
        right = load_block(b, (0, 0), b.shape)
        value = value * .5 + (left @ right).cast('f32') * .125
    store_block(out, (0, 0), value)


def snapshot_effects(a: Buffer, b: Buffer, out: Buffer, count, limit, enabled):
    if enabled:
        left = load_block(a, (0, 0), a.shape)
        value = constant_table((0.,)).broadcast_to(out.shape)
        remaining = count
        while remaining > 0:
            assert remaining > limit, 'snapshot iteration check'
            right = load_block(b, (0, 0), b.shape)
            store_block(a, (0, 0), left * 0)
            store_block(b, (0, 0), right * 0)
            value = value * .5 + (left @ right).cast('f32') * .125
            store_block(out, (0, 0), value)
            remaining = remaining - 1


def nested_snapshots(a: Buffer, b: Buffer, out: Buffer, count):
    value = constant_table((0.,)).broadcast_to(out.shape)
    for outer in range(count):
        left = load_block(a, (0, 0), a.shape)
        for inner in range(3):
            right = load_block(b, (0, 0), b.shape)
            value = value * .5 + (left @ right).cast('f32') * .125
        store_block(a, (0, 0), left * 0)
    store_block(out, (0, 0), value)


def trace(function, dtype='bf16', shape=(17, 33, 19)):
    m, k, n = shape
    args = [buffer_input('a', (m, k), dtype), buffer_input('b', (k, n), dtype),
            buffer_input('out', (m, n)), input_tensor('count', (), 'i32')]
    if function is snapshot_effects:
        args += [input_tensor('limit', (), 'i32'), input_tensor('enabled', (), 'bool')]
    return kernel(function).trace(*args)


def schedule(dtype):
    return Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')


class EffectOrderedPackingTests(unittest.TestCase):
    def test_default_source_selects_invariant_data_not_changing_reads(self):
        from llvmlite import binding
        for dtype in ('bf16', 'f16', 'i8'):
            for function in (left_snapshot, right_snapshot, changing_reads, snapshot_effects, nested_snapshots):
                value = trace(function, dtype)
                for bits in (128, 512):
                    target = replace(TARGET, sve_bits=bits)
                    with previous(): old = lower_sme(value, schedule(dtype), target)
                    new = lower_sme(value, schedule(dtype), target)
                    guards = lambda p: sum(bool(i.attrs.get('invariant_packing')) for i in walk(p.body))
                    if function is changing_reads:
                        self.assertEqual(ArmLLVMEmitter().emit(old), ArmLLVMEmitter().emit(new))
                    else:
                        self.assertGreater(guards(new), guards(old), function.__name__)
                    ArmCEmitter().emit(new)
                    binding.parse_assembly(ArmLLVMEmitter().emit(new)).verify()

    def test_batched_operand_and_one_trip_keep_previous_policy(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        for batch in ((), (2,)):
            for trips in (1, 3):
                x = input_tensor('x', (*batch, 17, 33), 'bf16')
                b = input_tensor('b', (*batch, 33, 19), 'bf16')
                initial = input_tensor('state', (*batch, 17, 19))
                def body(i, state, left, right):
                    token = assertion(as_tensor(0, 'i32'), i < 4, 'check', 'packing')
                    return state + after(token, left) @ right
                value = Kernel('packing_boundary', for_loop(trips, initial, body, captures=(x, b)))
                with previous(): old = lower_sme(value, schedule('bf16'), TARGET)
                new = lower_sme(value, schedule('bf16'), TARGET)
                if batch or trips == 1:
                    self.assertEqual(ArmLLVMEmitter().emit(old), ArmLLVMEmitter().emit(new))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 compute job required')
class NativeEffectOrderedPackingTests(unittest.TestCase):
    def test_snapshots_effects_fresh_inputs_and_failure_prefix(self):
        from aks import bfloat16_dtype, KernelAssertionError
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'effect-packing')
        rng = np.random.default_rng(241101)
        for backend in ('llvm', 'c'):
            for dtype in ('bf16', 'f16', 'i8'):
                numpy = bfloat16_dtype() if dtype == 'bf16' else 'f2' if dtype == 'f16' else 'i1'
                for function in (left_snapshot, right_snapshot, changing_reads, snapshot_effects, nested_snapshots):
                    count, limit, enabled = np.array(0, 'i4'), np.array(-1, 'i4'), np.array(True, '?')
                    with ExitStack() as lifetime:
                        calls, datasets = [], []
                        for candidate in (False, True):
                            arrays = [np.zeros((17, 33), numpy), np.zeros((33, 19), numpy), np.zeros((17, 19), 'f4')]
                            args = [*arrays, count]
                            if function is snapshot_effects: args += [limit, enabled]
                            with nullcontext() if candidate else previous():
                                entry = lifetime.enter_context(jit(function, compiler=compiler, backend=backend))
                                call = lifetime.enter_context(entry.prepare(*args))
                            calls.append(call)
                            datasets.append(arrays)
                        for steps, fail_at, active in ((0, -1, True), (1, -1, True), (5, -1, True),
                                                        (3, 1, True), (3, -1, False)):
                            count[...], limit[...], enabled[...] = steps, fail_at, active
                            fresh = [rng.integers(-3, 4, a.shape).astype(numpy) if dtype == 'i8'
                                     else rng.normal(0, .1, a.shape).astype(numpy) for a in datasets[0][:2]]
                            for call, arrays in zip(calls, datasets):
                                arrays[0][...], arrays[1][...] = fresh
                                arrays[2].fill(-2)
                                if function is snapshot_effects and active and 0 <= fail_at < steps:
                                    with self.assertRaises(KernelAssertionError): call()
                                else: call()
                            for old, new in zip(*datasets):
                                np.testing.assert_array_equal(old, new)
                            if function in (left_snapshot, right_snapshot, changing_reads):
                                product = fresh[0].astype('f8') @ fresh[1].astype('f8')
                                wanted = np.zeros_like(product)
                                for _ in range(steps): wanted = wanted * .5 + product * .125
                                np.testing.assert_allclose(datasets[1][2], wanted, rtol=.005, atol=3e-5)

    def test_guards_buffer_contract_and_compiler_free_replay(self):
        from aks import bfloat16_dtype, load_function
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'effect-packing-export'
        compiler = Compiler(cache_dir=root/'cache')
        rng = np.random.default_rng(241113)
        for backend in ('llvm', 'c'):
            for function in (left_snapshot, right_snapshot):
                a = guarded_copy(rng.normal(0, .1, (17, 33)).astype(bfloat16_dtype()))
                b = guarded_copy(rng.normal(0, .1, (33, 19)).astype(bfloat16_dtype()))
                output = guarded_empty((17, 19), 'f4')
                left, right, count = a.array, b.array, np.array(3, 'i4')
                with jit(function, compiler=compiler, backend=backend) as entry:
                    with self.assertRaisesRegex(ValueError, 'C-contiguous'):
                        entry.prepare(left[::-1], right, output.array, count)
                    with entry.prepare(left, right, output.array, count) as call:
                        call()
                        path = call.export(root/(backend+'-'+function.__name__))
                with patch.object(Compiler, '__init__', side_effect=AssertionError('AOT recompiled')):
                    with load_function(path) as loaded:
                        for trips in (0, 1, 5, 2):
                            count[...] = trips
                            a.array[...] = rng.normal(0, .1, a.array.shape)
                            b.array[...] = rng.normal(0, .1, b.array.shape)
                            loaded(left, right, output.array, count)
                            product = left.astype('f8') @ right.astype('f8')
                            wanted = np.zeros_like(product)
                            for _ in range(trips): wanted = wanted*.5 + product*.125
                            np.testing.assert_allclose(output.array, wanted, rtol=.005, atol=3e-5)
                            for allocation in (a, b, output): allocation.check()

