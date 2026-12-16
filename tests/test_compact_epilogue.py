"""Private matrix epilogues retain the next operand's explicit half precision."""
from contextlib import nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, for_loop, input_tensor, select


def chain(dtype, rows, width, *, escape=False, extra=False, late_bias=False):
    x = input_tensor('x', (rows, width))
    w = input_tensor('w', (width, width), dtype)
    bias = input_tensor('bias', (1, width))
    count = input_tensor('count', (), 'i32')
    def body(i, state, weight, offset):
        z = (state.cast(dtype) @ weight + offset if late_bias
             else (state + offset).cast(dtype) @ weight)
        activation = select(z > 0., z, z * .125)
        result = activation.cast(dtype) @ weight
        if extra:
            result = result + activation.cast(dtype) @ weight
        if escape:
            result = result + activation
        return result
    return Kernel('compact_epilogue_chain', for_loop(count, x, body, captures=(w, bias)))


def previous():
    return patch('aks.consumer_packing.select_operands', return_value=None)


def schedule(dtype):
    return Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')


class CompactEpilogueTests(unittest.TestCase):
    def test_private_half_export_and_fallback(self):
        from aks.arm import lower_sme
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from llvmlite import binding
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        for dtype in ('f16', 'bf16'):
            for rows, width, escape in ((32, 64, False), (32, 64, True), (17, 65, False)):
                graph = chain(dtype, rows, width, escape=escape)
                program = lower_sme(graph, schedule(dtype), TARGET)
                compact = [i for i in walk(program.body)
                           if i.op == 'arm_workspace_store_half_bits'
                           and i.attrs.get('region_matrix_epilogue')]
                self.assertEqual(bool(compact), not escape and rows == 32)
                with previous():
                    old = lower_sme(graph, schedule(dtype), TARGET)
                if compact:
                    self.assertLess(program.workspace_bytes, old.workspace_bytes)
                else:
                    self.assertEqual(ArmLLVMEmitter().emit(program), ArmLLVMEmitter().emit(old))
                ArmCEmitter().emit(program)
                binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    def test_does_not_expand_epilogue_discovery(self):
        import json
        from aks.arm import lower_sme
        from aks.region_epilogue import plan_epilogue
        from test_auto_schedule import TARGET
        for width in (64, 256, 512, 1024):
            graph = chain('bf16', 32, width, late_bias=True)
            selections = []
            for compact in (False, True):
                records = []
                def observe(*args, **kwargs):
                    plan = plan_epilogue(*args, **kwargs)
                    if plan is not None:
                        def encode(node):
                            return json.dumps(Kernel('selection', node).to_dict(include_sources=False), sort_keys=True)
                        records.append((encode(plan.product), tuple(sorted(encode(n) for n in plan.selected)),
                                        tuple(encode(n) for n in plan.exports)))
                    return plan
                with nullcontext() if compact else previous():
                    with patch('aks.region_epilogue.plan_epilogue', side_effect=observe):
                        lower_sme(graph, schedule('bf16'), TARGET)
                selections.append(records)
            self.assertEqual(*selections)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeCompactEpilogueTests(unittest.TestCase):
    def test_fresh_inputs_guards_rounding_and_aot(self):
        import numpy as np
        from aks import bfloat16_dtype, export_bundle, OperatorBundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'compact-epilogue'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(251025)
        for backend in ('c', 'llvm'):
            for dtype in ('f16', 'bf16'):
                for rows, width, extra in ((32, 64, False), (16, 48, True), (17, 65, False)):
                    graph = chain(dtype, rows, width, extra=extra)
                    half = bfloat16_dtype() if dtype == 'bf16' else np.float16
                    arrays = dict(x=guarded_copy(rng.normal(0, .05, (rows, width)).astype('f4')[:, ::-1]),
                                  w=guarded_copy(rng.normal(0, .05, (width, width)).astype(half)),
                                  bias=guarded_copy(rng.normal(0, .05, (1, width)).astype('f4')),
                                  count=guarded_copy(np.array(0, 'i4')))
                    data = {k: v.array for k, v in arrays.items()}
                    calls, outputs, guards = [], [], []
                    for enabled in (False, True):
                        from aks.arm import lower_sme
                        from aks import Target
                        from test_region_sme import walk
                        with nullcontext() if enabled else previous():
                            exe = compiler.build(graph, backend=backend, schedule=schedule(dtype))
                        if enabled and rows % 16 == width % 16 == 0 and not extra:
                            target = Target.host()
                            lowered = lower_sme(graph, schedule(dtype), target)
                            self.assertTrue(any(i.op == 'arm_workspace_store_half_bits'
                                                and i.attrs.get('region_matrix_epilogue')
                                                for i in walk(lowered.body)))
                        if enabled:
                            directory = root / f'{backend}-{dtype}-{rows}-{width}'
                            export_bundle(exe, directory)
                            with patch.object(Compiler, 'build', side_effect=AssertionError('AOT recompile')):
                                exe = OperatorBundle(directory).load()
                        output = guarded_empty((rows, width), 'f4')
                        workspace = guarded_empty((exe.workspace_bytes,), 'u1')
                        calls.append(exe.prepare(**data, outputs=(output.array,), workspace=workspace.array))
                        outputs.append(output.array)
                        guards.extend((output, workspace))
                    for steps in (-1, 0, 1, 3):
                        data['count'][...] = steps
                        data['x'][...] = rng.normal(0, .05, data['x'].shape)
                        data['bias'][...] = rng.normal(0, .05, data['bias'].shape)
                        for call in calls:
                            call()
                        np.testing.assert_array_equal(outputs[0].view('u4'), outputs[1].view('u4'))
                        expected = data['x'].astype('f8')
                        for _ in range(steps):
                            z = (expected + data['bias']).astype(half).astype('f8') @ data['w'].astype('f8')
                            a = np.where(z > 0, z, z * .125).astype(half).astype('f8')
                            expected = a @ data['w'].astype('f8') * (2 if extra else 1)
                        np.testing.assert_allclose(outputs[1], expected, rtol=.01, atol=3e-4)
                        for guard in (*arrays.values(), *guards):
                            guard.check()


if __name__ == '__main__':
    unittest.main()
