"""Shared row epilogues inside ordinary source loops and matrix chains."""
from contextlib import nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Buffer, Kernel, arange, for_loop, input_tensor, kernel, load_block, select, store_block


def normalize_project(a: Buffer, b: Buffer, c: Buffer, output: Buffer, count):
    value = load_block(a, (0, 0), a.shape)
    for i in range(count):
        weight = load_block(b, (0, 0), b.shape)
        projection = load_block(c, (0, 0), c.shape)
        scores = value.cast('bf16') @ weight
        probability = (scores - scores.max(1, keepdims=True)).exp()
        value = (probability / probability.sum(1, keepdims=True)).cast('bf16') @ projection
    store_block(output, (0, 0), value)


def activated_project(a: Buffer, b: Buffer, bias: Buffer, output: Buffer, count):
    value = load_block(a, (0, 0), a.shape)
    for i in range(count):
        weight = load_block(b, (0, 0), b.shape)
        offset = load_block(bias, (0, 0), bias.shape)
        scores = value.cast('bf16') @ weight
        scores = scores + offset
        value = select(scores > 0.0, scores, scores * 0.125)
    store_block(output, (0, 0), value)


def indexed_project(a: Buffer, b: Buffer, output: Buffer, count):
    value = load_block(a, (0, 0), a.shape)
    for i in range(count):
        weight = load_block(b, (0, 0), b.shape)
        scores = value.cast('bf16') @ weight
        columns = arange(b.shape[1]).reshape(1, b.shape[1])
        value = select(columns > i, scores, 0.0)
    store_block(output, (0, 0), value)


def previous():
    return patch('aks.region_epilogue.lower_epilogue', return_value=None)


def masked_graph(dtype, rows, width):
    x = input_tensor('x', (rows, width))
    b = input_tensor('b', (width, width), dtype)
    mask = input_tensor('mask', (rows, width), 'bool')
    maximum = input_tensor('maximum', (rows, 1))
    count = input_tensor('count', (), 'i32')
    def body(i, value, old_maximum, weight, valid):
        z = select(valid, (value.cast(dtype) @ weight) * .5, -1e30)
        m = z.max(1, keepdims=True)
        p = (z - m).exp()
        return p / p.sum(1, keepdims=True), m
    return Kernel('masked_matrix_recurrence', for_loop(count, (x, maximum), body, captures=(b, mask)))


class RegionEpilogueTests(unittest.TestCase):
    def test_source_pointwise_consumers_are_actually_fused(self):
        from aks.arm import lower_sme
        from aks.source_memory import buffer_input
        from test_auto_schedule import TARGET
        from test_bounded_regions import schedule
        from test_region_sme import walk
        for function in (activated_project, indexed_project):
            arguments = [buffer_input('a', (17, 33)), buffer_input('b', (33, 33), 'bf16')]
            if function is activated_project:
                arguments.append(buffer_input('bias', (1, 33)))
            arguments += [buffer_input('output', (17, 33)), input_tensor('count', (), 'i32')]
            program = lower_sme(kernel(function).trace(*arguments), schedule(True), TARGET)
            self.assertTrue(any(i.attrs.get('region_matrix_epilogue') for i in walk(program.body)))

    def test_multiple_outputs_and_types(self):
        from aks.arm import lower_sme
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from aks import Schedule
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        from llvmlite import binding
        for dtype in ('f32', 'f16', 'bf16'):
            for width in (1, 15, 16, 33, 64, 65):
                schedule = Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                program = lower_sme(masked_graph(dtype, 17, width), schedule, TARGET)
                self.assertTrue(any(i.attrs.get('region_matrix_epilogue') for i in walk(program.body)))
                ArmCEmitter().emit(program)
                binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    def test_source_without_pointwise_consumers_keeps_original_matrix(self):
        from aks.arm import lower_sme
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from aks.source_memory import buffer_input
        from test_auto_schedule import TARGET
        from test_bounded_regions import schedule
        from test_region_sme import walk
        from llvmlite import binding
        for rows, width in ((17, 33), (32, 64)):
            graph = kernel(normalize_project).trace(buffer_input('a', (rows, width)),
                buffer_input('b', (width, width), 'bf16'), buffer_input('c', (width, width), 'bf16'),
                buffer_input('output', (rows, width)), input_tensor('count', (), 'i32'))
            program = lower_sme(graph, schedule(True), TARGET)
            self.assertFalse(any(i.attrs.get('region_matrix_epilogue') for i in walk(program.body)))
            with previous():
                baseline = lower_sme(graph, schedule(True), TARGET)
            self.assertEqual(ArmLLVMEmitter().emit(program), ArmLLVMEmitter().emit(baseline))
            ArmCEmitter().emit(program)
            binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeRegionEpilogueTests(unittest.TestCase):
    def test_loop_index_in_fused_mask(self):
        from contextlib import ExitStack
        import numpy as np
        from aks import bfloat16_dtype, jit
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'indexed-epilogue')
        rng = np.random.default_rng(241029)
        for backend in ('llvm', 'c'):
            for rows, width in ((5, 15), (7, 65)):
                a = rng.normal(0, .1, (rows, width)).astype('f4')
                b = rng.normal(0, .1, (width, width)).astype(bfloat16_dtype())
                count = np.array(0, 'i4')
                calls, outputs = [], []
                with ExitStack() as stack:
                    for enabled in (False, True):
                        output = np.empty_like(a)
                        with nullcontext() if enabled else previous():
                            entry = stack.enter_context(jit(indexed_project, compiler=compiler, backend=backend))
                            call = stack.enter_context(entry.prepare(a, b, output, count))
                        calls.append(call)
                        outputs.append(output)
                    for steps in (0, 1, 3):
                        count[...] = steps
                        a[...] = rng.normal(0, .1, a.shape)
                        for call in calls:
                            call()
                        np.testing.assert_allclose(*outputs, rtol=2e-6, atol=3e-6)
                        expected = a.astype('f8')
                        for i in range(steps):
                            z = expected.astype(bfloat16_dtype()).astype('f8') @ b.astype('f8')
                            expected = np.where(np.arange(width) > i, z, 0.)
                        np.testing.assert_allclose(outputs[1], expected, rtol=.01, atol=5e-4)

    def test_default_source_activation_and_broadcast(self):
        from contextlib import ExitStack
        import numpy as np
        from aks import bfloat16_dtype, jit
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'source-epilogue')
        rng = np.random.default_rng(241028)
        for backend in ('llvm', 'c'):
            for rows, width in ((5, 15), (17, 33), (32, 64), (7, 65), (32, 129)):
                values = [rng.normal(0, .1, (rows, width)).astype('f4'),
                          rng.normal(0, .1, (width, width)).astype(bfloat16_dtype()),
                          rng.normal(0, .1, (1, width)).astype('f4')]
                count = np.array(0, 'i4')
                calls, outputs = [], []
                with ExitStack() as stack:
                    for enabled in (False, True):
                        out = np.empty_like(values[0])
                        with nullcontext() if enabled else previous():
                            entry = stack.enter_context(jit(activated_project, compiler=compiler, backend=backend))
                            call = stack.enter_context(entry.prepare(*values, out, count))
                        calls.append(call)
                        outputs.append(out)
                    for steps in (0, 1, 3):
                        count[...] = steps
                        for value in values:
                            value[...] = rng.normal(0, .1, value.shape)
                        for call in calls:
                            call()
                        np.testing.assert_allclose(*outputs, rtol=2e-6, atol=3e-6)
                        expected = values[0].astype('f8')
                        for _ in range(steps):
                            z = expected.astype(bfloat16_dtype()).astype('f8') @ values[1].astype('f8') + values[2]
                            expected = np.where(z > 0, z, z * .125)
                        np.testing.assert_allclose(outputs[1], expected, rtol=.01, atol=5e-4)

    def test_masked_multioutput_replay_guards_and_export(self):
        import numpy as np
        from aks import bfloat16_dtype, Schedule, OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'epilogue-contracts'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(241026)
        for backend in ('llvm', 'c'):
            for dtype in ('f32', 'f16', 'bf16'):
                for width in (15, 33, 64):
                    rows = 5
                    graph = masked_graph(dtype, rows, width)
                    schedule = Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                                        bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                    arrays = dict(x=guarded_copy(rng.normal(0, .1, (rows, width)).astype('f4')[:, ::-1]),
                        b=guarded_copy(rng.normal(0, .1, (width, width)).astype(
                            bfloat16_dtype() if dtype == 'bf16' else 'f2' if dtype == 'f16' else 'f4')),
                        maximum=guarded_copy(np.zeros((rows, 1), 'f4')),
                        mask=guarded_copy(rng.integers(0, 2, (rows, width)).astype('?')),
                        count=guarded_copy(np.array(0, 'i4')))
                    data = {key: value.array for key, value in arrays.items()}
                    calls, outputs, guards = [], [], []
                    for optimized in (False, True):
                        with nullcontext() if optimized else previous():
                            executable = compiler.build(graph, backend=backend, schedule=schedule)
                        if optimized:
                            directory = root / f'{backend}-{dtype}-{width}'
                            export_bundle(executable, directory)
                            executable = OperatorBundle(directory).load()
                        result = [guarded_empty((rows, width), 'f4'), guarded_empty((rows, 1), 'f4')]
                        workspace = guarded_empty((executable.workspace_bytes,), 'u1')
                        calls.append(executable.prepare(**data, outputs=tuple(r.array for r in result), workspace=workspace.array))
                        outputs.append(result)
                        guards.extend((*result, workspace))
                    for count in (0, 1, 3):
                        data['count'][...] = count
                        data['x'][...] = rng.normal(0, .1, data['x'].shape)
                        data['mask'][...] = rng.integers(0, 2, data['mask'].shape)
                        data['mask'][0] = False
                        for call in calls:
                            call()
                        expected = graph.interpret(**data)
                        for a, b, ref in zip(*outputs, expected):
                            np.testing.assert_allclose(a.array, b.array, rtol=3e-5, atol=3e-5)
                            np.testing.assert_allclose(b.array, ref, rtol=.005, atol=3e-5)
                        for guard in (*arrays.values(), *guards):
                            guard.check()

    def test_source_pairs_and_independent_reference(self):
        from contextlib import ExitStack
        import numpy as np
        from aks import bfloat16_dtype, jit
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'epilogue')
        rng = np.random.default_rng(261024)
        for backend in ('llvm', 'c'):
            for rows, width in ((17, 33), (32, 64), (64, 129)):
                arrays = [rng.normal(0, .1, (rows, width)).astype('f4')]
                arrays += [rng.normal(0, .1, (width, width)).astype(bfloat16_dtype()) for _ in range(2)]
                count = np.array(0, 'i4')
                with ExitStack() as stack:
                    calls, outputs = [], []
                    for optimized in (False, True):
                        out = np.empty_like(arrays[0])
                        with nullcontext() if optimized else previous():
                            entry = stack.enter_context(jit(normalize_project, compiler=compiler, backend=backend))
                            call = stack.enter_context(entry.prepare(*arrays, out, count))
                            self.assertTrue(all(s.matrix_engine == 'sme' for s in call.compiled.stage_schedules))
                            calls.append(call)
                        outputs.append(out)
                    for steps in (0, 1, 3):
                        count[...] = steps
                        arrays[0][...] = rng.normal(0, .1, arrays[0].shape)
                        for call in calls:
                            call()
                        np.testing.assert_allclose(*outputs, rtol=2e-6, atol=3e-6)
                        expected = arrays[0].astype('f8')
                        for _ in range(steps):
                            scores = expected.astype(bfloat16_dtype()).astype('f8') @ arrays[1].astype('f8')
                            p = np.exp(scores - scores.max(1, keepdims=True))
                            expected = (p / p.sum(1, keepdims=True)).astype(bfloat16_dtype()).astype('f8') @ arrays[2].astype('f8')
                        np.testing.assert_allclose(outputs[1], expected, rtol=.005, atol=3e-5)


if __name__ == '__main__':
    unittest.main()
