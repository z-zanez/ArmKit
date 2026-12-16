"""Private arithmetic packing respects batch reuse and snapshot boundaries."""
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Buffer, Kernel, input_tensor, load_block, store_block
from aks.region_operands import fused_snapshot_operand, operand_consumers
from test_auto_schedule import TARGET
from test_region_operand_expressions import graph
from test_region_sme_packed import schedule_for


def previous():
    return patch('aks.region_operands.fused_snapshot_operand',
                 side_effect=lambda d, a, p: len(a.shape) == 2 and fused_snapshot_operand(d, a, p))


def source(a: Buffer, b: Buffer, output: Buffer, count):
    zeros = (0,) * len(output.shape)
    value = load_block(output, zeros, output.shape)
    for step in range(count):
        left = load_block(a, (0,) * len(a.shape), a.shape)
        right = load_block(b, (0,) * len(b.shape), b.shape)
        value = value + (left * .5 + .1).cast('bf16') @ (right * .25).cast('bf16')
    store_block(output, zeros, value)


class BatchedOperandTests(unittest.TestCase):
    def test_reserved_reads_are_not_completed_reads(self):
        from aks.assertions import after
        from aks.ir import as_tensor
        from aks.source_memory import buffer_input, trace_call
        read, token = trace_call(load_block,
            (buffer_input('a', (2, 32, 64), 'f32'), (0, 0, 0), (2, 32, 64)), {}, as_tensor(0, 'i32'))
        operand = after(token, (read * .5).cast('bf16'))
        product = operand @ input_tensor('b', (2, 64, 32), 'bf16')
        kernel = Kernel('completed_read', product)
        driver = SimpleNamespace(materialized={read: (0, 'f32')}, region_values={},
            lanes=16, target=TARGET, packing_consumers=operand_consumers(kernel.nodes),
            packing_outputs=set(kernel.outputs), packing_completed_reads=set())
        self.assertFalse(fused_snapshot_operand(driver, operand, product))
        driver.packing_completed_reads.add(read)
        self.assertTrue(fused_snapshot_operand(driver, operand, product))
        driver.materialized.clear()
        self.assertFalse(fused_snapshot_operand(driver, operand, product))

    def test_batch_work_and_escaping_values(self):
        for left_batch, right_batch, accepted in (
                ((2,), (2,), True), ((2, 3), (2, 3), True),
                ((1,), (4,), True), ((), (4,), True), ((2, 1), (1, 3), False)):
            a = input_tensor('a', (*left_batch, 32, 64))
            b = input_tensor('b', (*right_batch, 64, 32), 'bf16')
            operand = (a * .5).exp().cast('bf16')
            product = operand @ b
            kernel = Kernel('batch_proof', product)
            driver = SimpleNamespace(materialized={}, region_values={}, lanes=16, target=TARGET,
                packing_consumers=operand_consumers(kernel.nodes), packing_outputs=set(kernel.outputs))
            self.assertEqual(fused_snapshot_operand(driver, operand, product), accepted)
            driver.packing_outputs.add(operand)
            self.assertFalse(fused_snapshot_operand(driver, operand, product))

    def test_batched_emission_and_workspace(self):
        from aks.arm import lower_sme
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from llvmlite import binding
        for dtype in ('bf16', 'f16', 'i8'):
            for axis in (0, 1, 2):
                value = graph(dtype, m=33, k=17, n=31, axis=axis,
                              left_batch=(2, 3), right_batch=(2, 3))
                for bits in (128, 512):
                    target = replace(TARGET, sve_bits=bits)
                    with previous(): before = lower_sme(value, schedule_for(dtype), target)
                    after = lower_sme(value, schedule_for(dtype), target)
                    self.assertLess(after.workspace_bytes, before.workspace_bytes)
                    ArmCEmitter().emit(after)
                    binding.parse_assembly(ArmLLVMEmitter().emit(after)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 compute job required')
class NativeBatchedOperandTests(unittest.TestCase):
    def test_types_controls_and_batch_broadcasts(self):
        import numpy as np
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'batched-operands')
        rng = np.random.default_rng(241071)
        for dtype in ('bf16', 'f16', 'i8'):
            for batch_a, batch_b, control in (((2,), (2,), 'for'), ((2, 3), (2, 3), 'while'),
                    ((2, 1), (1, 3), 'conditional'), ((), (3,), 'for'),
                    ((3,), (), 'for'), ((1,), (3,), 'while')):
                value = graph(dtype, m=33, k=17, n=31, axis=2, control=control,
                              left_batch=batch_a, right_batch=batch_b)
                for backend in ('llvm', 'c'):
                    scale = 2. if dtype == 'i8' else .03
                    arrays = {n.attr('name'): guarded_copy(rng.normal(0, scale, n.shape).astype('f4'))
                              for n in value.inputs if n.shape}
                    bindings = {name: item.array[..., ::-1] if name in ('a', 'b') else item.array
                                for name, item in arrays.items()}
                    count = np.array(0, 'i4')
                    calls, guards = [], []
                    for enabled in (False, True):
                        with nullcontext() if enabled else previous():
                            exe = compiler.build(value, backend=backend, schedule=schedule_for(dtype))
                        out = guarded_empty(value.outputs[0].shape, 'f4')
                        work = guarded_empty((exe.workspace_bytes,), 'u1')
                        calls.append(exe.prepare(**bindings, count=count,
                                                 outputs=(out.array,), workspace=work.array))
                        guards.append((out, work))
                    for steps in (0, 1, 3):
                        count[...] = steps
                        for item in arrays.values(): item.array[...] = rng.normal(0, scale, item.array.shape)
                        for call in calls: call()
                        np.testing.assert_array_equal(guards[0][0].array, guards[1][0].array)
                        expected, = value.interpret(**bindings, count=count)
                        np.testing.assert_allclose(guards[1][0].array, expected, rtol=.005, atol=3e-5)
                        for item in arrays.values(): item.check()
                        for pair in guards:
                            for item in pair: item.check()

    def test_default_source_and_fresh_buffer_inputs(self):
        import numpy as np
        from aks import bfloat16_dtype, jit
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'batched-source')
        rng = np.random.default_rng(241072)
        for backend in ('llvm', 'c'):
            with ExitStack() as lifetime:
                a = rng.normal(0, .03, (2, 33, 17)).astype('f4')
                b = rng.normal(0, .03, (2, 17, 31)).astype('f4')
                count = np.array(3, 'i4')
                outputs, calls = [], []
                selected = []
                def prove(driver, operand, product):
                    accepted = fused_snapshot_operand(driver, operand, product)
                    selected.append((operand.shape, accepted))
                    return accepted
                for enabled in (False, True):
                    out = np.zeros((2, 33, 31), 'f4')
                    with patch('aks.region_operands.fused_snapshot_operand', side_effect=prove) if enabled else previous():
                        entry = lifetime.enter_context(jit(source, compiler=compiler, backend=backend))
                        call = lifetime.enter_context(entry.prepare(a, b, out, count))
                    outputs.append(out)
                    calls.append(call)
                self.assertTrue(any(accepted and len(shape) > 2 for shape, accepted in selected),
                                (calls[1].compiled.schedule, selected))
                self.assertLessEqual(calls[1].compiled.executable.workspace_bytes,
                                     calls[0].compiled.executable.workspace_bytes)
                for steps in (0, 1, 3):
                    count[...] = steps
                    a[...] = rng.normal(0, .03, a.shape)
                    b[...] = rng.normal(0, .03, b.shape)
                    for out, call in zip(outputs, calls):
                        out.fill(0)
                        call()
                    np.testing.assert_array_equal(*outputs)
                    left = (a * .5 + .1).astype(bfloat16_dtype()).astype('f8')
                    right = (b * .25).astype(bfloat16_dtype()).astype('f8')
                    np.testing.assert_allclose(outputs[1], steps * (left @ right), rtol=.005, atol=3e-5)


if __name__ == '__main__': unittest.main()
