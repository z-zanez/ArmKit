"""Private pointwise producers compose with packed matrix regions."""
from contextlib import nullcontext
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Buffer, Kernel, cond, for_loop, input_tensor, load_block, store_block, while_loop
from aks.region_operands import fused_snapshot_operand, operand_consumers
from test_auto_schedule import TARGET
from test_region_sme_packed import schedule_for


def previous():
    return patch('aks.region_operands.fused_snapshot_operand', return_value=False)


def graph(dtype='bf16', m=32, k=64, n=32, axis=0, kind='affine', control='for',
          left_batch=(), right_batch=()):
    a, b = input_tensor('a', (*left_batch, m, k)), input_tensor('b', (*right_batch, k, n))
    output_shape = (a @ b).shape
    initial, count = input_tensor('initial', output_shape), input_tensor('count', (), 'i32')
    def convert(x):
        return x.cast(dtype, rounding='nearest_even', saturate=True) if dtype == 'i8' else x.cast(dtype)
    def transform(x):
        value = x * .5 + .1
        if kind == 'exp': value = value.exp()
        if kind == 'nested': value = value.sin().exp()
        if dtype == 'i8': value = (value * 8).round_even()
        return convert(value)
    def body(out, left, right):
        left = transform(left) if axis in (0, 2) else convert(left)
        right = transform(right) if axis in (1, 2) else convert(right)
        value = left @ right
        return out + (value.cast('f32') if dtype == 'i8' else value)
    if control == 'conditional':
        output = cond(count > 0, body, lambda out, left, right: out, captures=(initial, a, b))
    elif control == 'while':
        output, _ = while_loop(lambda out, i, left, right: i > 0, (initial, count),
            lambda out, i, left, right: (body(out, left, right), i - 1), captures=(a, b))
    else:
        output = for_loop(count, initial, lambda i, out, left, right: body(out, left, right), captures=(a, b))
    return Kernel('packed_expression', output)


def source(a: Buffer, b: Buffer, out: Buffer, count, limit, enabled):
    if enabled:
        value = load_block(out, (0, 0), out.shape)
        remaining = count
        while remaining > 0:
            assert remaining <= limit, 'packed expression'
            left = load_block(a, (0, 0), a.shape)
            right = load_block(b, (0, 0), b.shape)
            store_block(a, (0, 0), left * 0)
            value = value + (left * .5 + .1).cast('bf16') @ (right * .25).cast('bf16')
            remaining = remaining - 1
        store_block(out, (0, 0), value)


class RegionOperandExpressionTests(unittest.TestCase):
    def test_private_proof_and_shared_boundaries(self):
        a, b = input_tensor('a', (32, 64)), input_tensor('b', (64, 32), 'bf16')
        p = (a * .5).exp()
        operand = p.cast('bf16')
        product = operand @ b
        def driver(outputs):
            kernel = Kernel('proof', outputs)
            return SimpleNamespace(materialized={}, region_values={}, lanes=16, target=TARGET,
                packing_consumers=operand_consumers(kernel.nodes), packing_outputs=set(kernel.outputs))
        self.assertTrue(fused_snapshot_operand(driver(product), operand, product))
        self.assertFalse(fused_snapshot_operand(driver((product, p)), operand, product))
        self.assertFalse(fused_snapshot_operand(driver((product, p.sum(1))), operand, product))
        # A completed shared snapshot is loaded, not recomputed.
        shared = driver((product, p.sum(1)))
        shared.materialized[p] = (0, 'f32')
        self.assertFalse(fused_snapshot_operand(shared, operand, product))
        narrow = graph(m=1, k=64)
        # Legality does not justify amplifying vector math in a narrow column pack.
        node = next(n for n in narrow.semantic_nodes if n.op == 'matmul')
        self.assertFalse(fused_snapshot_operand(driver(product), node.args[0], node))

    def test_codegen_selection_workspace_and_lengths(self):
        from aks.arm import lower_sme
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from llvmlite import binding
        for dtype in ('bf16', 'f16', 'i8'):
            for axis in (0, 1, 2):
                value = graph(dtype, m=33, k=17, n=31, axis=axis)
                for bits in (128, 512):
                    target = replace(TARGET, sve_bits=bits, sme_bits=512)
                    schedule = schedule_for(dtype)
                    with previous(): before = lower_sme(value, schedule, target)
                    with patch('aks.region_operands.fused_snapshot_operand', wraps=fused_snapshot_operand) as calls:
                        after = lower_sme(value, schedule, target)
                    self.assertTrue(calls.call_count)
                    self.assertLess(after.workspace_bytes, before.workspace_bytes)
                    ArmCEmitter().emit(after)
                    binding.parse_assembly(ArmLLVMEmitter().emit(after)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 compute job required')
class NativeRegionOperandExpressionTests(unittest.TestCase):
    def test_native_types_controls_tails_and_fresh_inputs(self):
        import numpy as np
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'operand-expressions')
        rng = np.random.default_rng(241051)
        for dtype in ('bf16', 'f16', 'i8'):
            for control, axis, kind in (('for', 0, 'affine'), ('while', 1, 'exp'), ('conditional', 2, 'nested')):
                value = graph(dtype, m=33, k=17, n=31, axis=axis, kind=kind, control=control)
                for backend in ('llvm', 'c'):
                    scale = 2. if dtype == 'i8' else .03
                    arrays = {name: guarded_copy(rng.normal(0, scale, shape).astype('f4'))
                        for name, shape in (('a', (33, 17)), ('b', (17, 31)), ('initial', (33, 31)))}
                    count = np.array(0, 'i4')
                    calls, guards = [], []
                    for enabled in (False, True):
                        with nullcontext() if enabled else previous():
                            exe = compiler.build(value, backend=backend, schedule=schedule_for(dtype))
                        output, work = guarded_empty((33, 31), 'f4'), guarded_empty((exe.workspace_bytes,), 'u1')
                        calls.append(exe.prepare(**{k:v.array for k,v in arrays.items()}, count=count,
                                                 outputs=(output.array,), workspace=work.array))
                        guards.append((output, work))
                    for steps in (0, 1, 3):
                        count[...] = steps
                        for data in arrays.values(): data.array[...] = rng.normal(0, scale, data.array.shape)
                        for call in calls: call()
                        np.testing.assert_allclose(guards[0][0].array, guards[1][0].array, rtol=2e-6, atol=2e-7)
                        expected, = value.interpret(**{k:v.array for k,v in arrays.items()}, count=count)
                        np.testing.assert_allclose(guards[1][0].array, expected, rtol=.005, atol=3e-5)
                        for data in arrays.values(): data.check()
                        for pair in guards:
                            for data in pair: data.check()

    def test_source_snapshot_effects_and_failure_prefix(self):
        import numpy as np
        from aks import jit
        from aks.runtime import Compiler
        from contextlib import ExitStack
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'operand-source')
        rng = np.random.default_rng(241052)
        for backend in ('llvm', 'c'):
            with ExitStack() as stack:
                calls, buffers = [], []
                count, limit, enabled = np.array(3, 'i4'), np.array(3, 'i4'), np.array(True, '?')
                for candidate in (False, True):
                    a, b, output = (np.zeros(s, 'f4') for s in ((32, 64), (64, 32), (32, 32)))
                    with nullcontext() if candidate else previous():
                        entry = stack.enter_context(jit(source, compiler=compiler, backend=backend))
                        call = stack.enter_context(entry.prepare(a, b, output, count, limit, enabled))
                    calls.append(call)
                    buffers.append((a, b, output))
                for active, steps, bound in ((True, 3, 3), (True, 0, 3), (True, 3, 2), (False, 3, 3)):
                    enabled[...], count[...], limit[...] = active, steps, bound
                    initial = [rng.normal(0, .03, data.shape).astype('f4') for data in buffers[0]]
                    for data, call in zip(buffers, calls):
                        for target, original in zip(data, initial): target[...] = original
                        if active and steps > bound:
                            with self.assertRaises(Exception): call()
                        else: call()
                    for old, new in zip(*buffers): np.testing.assert_allclose(old, new, rtol=2e-6, atol=2e-7)
                    if not active or steps == 0 or steps > bound:
                        for got, expected in zip(buffers[1], initial): np.testing.assert_array_equal(got, expected)


if __name__ == '__main__': unittest.main()
