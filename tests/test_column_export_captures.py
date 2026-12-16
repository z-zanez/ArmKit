"""Column reductions preserve typed epilogues and private capture addresses."""
from dataclasses import replace
import os
from pathlib import Path
import unittest

from aks import Kernel, Schedule, arange, for_loop, input_tensor, select


def graph(dtype='bf16', rows=19, width=35):
    initial = input_tensor('a', (rows, width))
    weight = input_tensor('b', (width, width), dtype)
    count = input_tensor('count', (), 'i32')
    limit = input_tensor('limit', (), 'i32')
    enabled = input_tensor('enabled', (), 'bool')
    scale = input_tensor('scale', (), 'f32')
    def step(i, value, b, end, flag, factor):
        row = arange(rows).reshape(rows, 1)
        valid = flag & (factor > 0.) & (row + i < end)
        score = select(valid, (value.cast(dtype) @ b) * factor, -.25)
        return score - score.max(0, keepdims=True) + score.min(0, keepdims=True)
    return Kernel('typed_column_capture', for_loop(count, initial, step,
                  captures=(weight, limit, enabled, scale)))


def schedule(dtype, enabled=True):
    return Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict',
                    _column_exports=enabled)


class ColumnCaptureTests(unittest.TestCase):
    def test_typed_captures_emit_without_parent_input_aliases(self):
        from aks.arm import lower_sme
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from aks.atomic_memory import _walk
        from test_auto_schedule import TARGET
        from llvmlite import binding
        for dtype in ('f32', 'bf16'):
            for bits in (128, 512):
                selected = replace(schedule(dtype), tile=(bits // 32, bits // 16, 32))
                program = lower_sme(graph(dtype), selected,
                                    replace(TARGET, sve_bits=bits, sme_bits=bits))
                instructions = tuple(_walk(program.body))
                self.assertTrue(any(i.attrs.get('column_export') for i in instructions))
                for ins in instructions:
                    if ins.op == 'arm_stream':
                        self.assertFalse(any('input' in nested.attrs for nested in _walk(ins.body)))
                ArmCEmitter().emit(program)
                binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeColumnCaptureTests(unittest.TestCase):
    def test_typed_masks_fresh_scalars_tails_and_output_guards(self):
        import numpy as np
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'column-captures')
        rng = np.random.default_rng(261102)
        for backend in ('llvm', 'c'):
            for dtype in ('f32', 'bf16'):
                storage = 'f4' if dtype == 'f32' else bfloat16_dtype()
                for rows, width in ((3, 7), (19, 35), (33, 65)):
                    a = rng.normal(0, .1, (rows, width)).astype('f4')
                    b = rng.normal(0, .1, (width, width)).astype(storage)
                    count, limit = np.array(0, 'i4'), np.array(0, 'i4')
                    enabled, scale = np.array(False), np.array(0., 'f4')
                    owners = [np.full(rows * width + 32, 1234., 'f4') for _ in range(2)]
                    outputs = [v[16:-16].reshape(rows, width) for v in owners]
                    calls = []
                    for fused, output in zip((False, True), outputs):
                        exe = compiler.build(graph(dtype, rows, width), backend=backend,
                                             schedule=schedule(dtype, fused))
                        calls.append(exe.native(compiler).prepare(a=a, b=b, outputs=(output,),
                            count=count, limit=limit, enabled=enabled, scale=scale))
                    for steps, end, flag, factor in ((0, 1, True, .5), (1, rows, False, 2.),
                                                   (2, rows-1, True, .75), (3, 1, True, -.25)):
                        count[...], limit[...], enabled[...], scale[...] = steps, end, flag, factor
                        a[...] = rng.normal(0, .1, a.shape)
                        for output in outputs:
                            output.fill(1234.)
                        for call in calls:
                            call()
                        np.testing.assert_array_equal(outputs[0].view('u4'), outputs[1].view('u4'))
                        expected = a.astype('f8')
                        for i in range(steps):
                            score = np.where(flag & (factor > 0.) & (np.arange(rows)[:, None]+i < end),
                                (expected.astype(storage).astype('f8') @ b.astype('f8'))*factor, -.25)
                            expected = score - score.max(0, keepdims=True) + score.min(0, keepdims=True)
                        np.testing.assert_allclose(outputs[1], expected, rtol=.01, atol=3e-4)
                        for owner in owners:
                            np.testing.assert_array_equal(owner[:16], 1234.)
                            np.testing.assert_array_equal(owner[-16:], 1234.)


if __name__ == '__main__':
    unittest.main()
