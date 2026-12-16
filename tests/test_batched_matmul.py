"""Batch semantics, generated execution and separately gated native validation."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import DType, Kernel, Schedule, Target, input_tensor, kernel, nn
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from aks.partition import partition
from test_ordering_llvm import execute_host


@kernel
def batch_probabilities(a, b):
    return nn.softmax(a @ b)


@kernel
def batch_branch(a, b, flag):
    if flag:
        result = a @ b
    else:
        result = (a @ b) + 1
    return result


def reference(a, b):
    dtype = np.float64 if a.dtype == np.dtype('f8') else (np.float32 if a.dtype.kind == 'f' or a.dtype.name == 'bfloat16' else np.int32)
    a, b = a.astype(dtype), b.astype(dtype)
    shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + (a.shape[-2], b.shape[-1])
    out = np.zeros(shape, dtype=dtype)
    for k in range(a.shape[-1]):
        out += a[..., :, k, None] * b[..., None, k, :]
    return out


def sample(shape, dtype, seed=103):
    rng = np.random.default_rng(seed)
    if dtype in ('i8', 'u8', 'i32'):
        return rng.integers(0 if dtype == 'u8' else -7, 8, size=shape).astype(DType(dtype).numpy_name)
    return rng.normal(size=shape).astype(DType(dtype).numpy_name)


SHAPES = (((2, 3, 5), (2, 5, 7)), ((2, 1, 3, 5), (1, 4, 5, 7)),
          ((3, 5), (2, 5, 7)), ((2, 3, 5), (5, 7)),
          ((0, 3, 5), (1, 5, 7)), ((2, 0, 5), (5, 7)),
          ((2, 3, 0), (1, 0, 7)), ((2, 3, 5), (5, 0)))


class BatchedMatmulTests(unittest.TestCase):
    def test_types_broadcast_empty_and_roundtrip(self):
        for dtype in ('f16', 'bf16', 'f32', 'f64', 'i8', 'u8', 'i32'):
            for left, right in SHAPES:
                a, b = input_tensor('a', left, dtype), input_tensor('b', right, dtype)
                graph = Kernel('batch', a @ b)
                arrays = dict(a=sample(left, dtype), b=sample(right, dtype, 204))
                actual = graph.interpret(**arrays)[0]
                expected = reference(**arrays)
                np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
                self.assertEqual((a @ b).dtype, a.dtype.accumulator)
                self.assertEqual(Kernel.from_json(graph.to_json()).digest, graph.digest)
                self.assertEqual((a @ b).op, 'batched_matmul')

    def test_symbolic_binding_and_invalid_contracts(self):
        a, b = input_tensor('a', ('B', 3, 'K')), input_tensor('b', (1, 'K', 7))
        graph = Kernel('symbols', a @ b)
        arrays = dict(a=sample((2, 3, 5), 'f32'), b=sample((1, 5, 7), 'f32'))
        bound = graph.bind(arrays)
        self.assertEqual(bound.outputs[0].shape, (2, 3, 7))
        np.testing.assert_allclose(graph.interpret(**arrays)[0], reference(**arrays), atol=2e-6)
        for left, right in (((3,), (3, 7)), ((2, 3, 5), (3, 5, 7)), ((2, 3, 5), (2, 4, 7))):
            with self.assertRaises(ValueError): input_tensor('a', left) @ input_tensor('b', right)
        with self.assertRaises(TypeError): a @ input_tensor('b', (1, 'K', 7), 'i32')
        with self.assertRaises(TypeError): input_tensor('a', (2, 3, 5), 'bool') @ input_tensor('b', (5, 7), 'bool')
        from aks.ir import _rebuild, block_scaled_matmul
        with self.assertRaises(ValueError): _rebuild('matmul', (a, b), {}, a.dtype)
        x, y = input_tensor('x', (3, 5)), input_tensor('y', (5, 7))
        self.assertEqual((x @ y).op, 'matmul')
        with self.assertRaises(ValueError): _rebuild('batched_matmul', (x, y), {}, x.dtype)
        with self.assertRaises(ValueError):
            block_scaled_matmul(input_tensor('a', (2, 3, 5), 'i8'), input_tensor('b', (5, 7), 'i8'),
                                input_tensor('sa', (1, 1)), input_tensor('sb', (1, 1)), block=(8, 8, 8))

    def test_composition_transpose_views_and_source(self):
        a, b = input_tensor('a', (2, 5, 3)), input_tensor('b', (2, 7, 5))
        av, bv = a.transpose(0, 2, 1), b.transpose(0, 2, 1)
        values = dict(a=sample(a.shape, 'f32'), b=sample(b.shape, 'f32'))
        graph = batch_probabilities.trace(av, bv)
        self.assertTrue(graph.has_sources)
        logits = reference(values['a'].transpose(0, 2, 1), values['b'].transpose(0, 2, 1))
        logits -= logits.max(-1, keepdims=True)
        wanted = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
        np.testing.assert_allclose(graph.interpret(**values)[0], wanted, rtol=3e-6, atol=3e-6)
        sliced = Kernel('sliced', av[:, ::-1, :] @ bv[:, :, ::-1])
        np.testing.assert_allclose(sliced.interpret(**values)[0],
            reference(values['a'].transpose(0, 2, 1)[:, ::-1], values['b'].transpose(0, 2, 1)[:, :, ::-1]), atol=3e-6)

    def test_partition_batch_rows_columns_and_grid(self):
        a, b = input_tensor('a', (2, 1, 3, 5)), input_tensor('b', (1, 4, 5, 7))
        values = dict(a=sample(a.shape, 'f32'), b=sample(b.shape, 'f32'))
        graph = Kernel('partition_batch', (a @ b) + 1)
        expected = reference(**values) + 1
        schedules = [Schedule(threads=2, task_axis=axis, task_rows=2) for axis in range(4)]
        schedules.append(Schedule(threads=2, task_shape=(1, 2, 2, 3)))
        for schedule in schedules:
            plan = partition(graph, schedule)
            out = np.full_like(expected, np.nan)
            for task in plan.tasks:
                plan.output_view(out, task)[...] = task.kernel.interpret(**task.bind(values))[0]
            np.testing.assert_allclose(out, expected, atol=3e-6)

    def test_discovery_and_sve_register_blocking(self):
        from aks import plan_schedules
        from test_auto_schedule import offline_compiler
        a, b = input_tensor('a', (2, 5, 9)), input_tensor('b', (1, 9, 19))
        graph = Kernel('blocked_batch', a @ b)
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        plan = plan_schedules(graph, target=target, compiler=offline_compiler())
        self.assertTrue(any(c.schedule.matrix_engine == 'sve' for c in plan.configurations))
        with self.assertRaises(ValueError):
            lower_sve(graph, Schedule(matrix_engine='sve', tile=(8, 64, 1)), target)
        program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(4, 32, 1), workspace_reuse=True), target)
        source = VectorCEmitter().emit(program)
        self.assertIn('svmla', source)
        self.assertNotIn('cblas', source)
        def walk(body):
            for instruction in body:
                yield instruction
                yield from walk(instruction.body)
        reductions = [i for i in walk(program.body) if i.op == 'reduce_group']
        self.assertEqual([len(i.attrs['accs']) for i in reductions], [8, 2])
        for emitter in (CEmitter, LLVMEmitter): emitter().emit(lower(graph, Schedule()))


@unittest.skipUnless(importlib.util.find_spec('llvmlite'), 'optional LLVM required')
class BatchedMatmulLLVMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from llvmlite import binding as llvm
        cls.llvm = llvm
        llvm.initialize_all_targets()
        llvm.initialize_all_asmprinters()

    def test_host_generated_types_broadcast_and_strides(self):
        for dtype in ('bf16', 'f32', 'f64', 'i8', 'u8', 'i32'):
            for left, right in SHAPES:
                a, b = input_tensor('a', left, dtype), input_tensor('b', right, dtype)
                graph = Kernel('batch', a @ b)
                for reverse in (False, True):
                    arrays = dict(a=sample(left, dtype), b=sample(right, dtype))
                    if reverse: arrays = {k: v[..., ::-1] for k, v in arrays.items()}
                    wanted = reference(**arrays)
                    actual = execute_host(self.llvm, graph, arrays, (wanted,))[0]
                    np.testing.assert_allclose(actual, wanted, rtol=3e-6, atol=3e-6)

    def test_sve_types_tiles_and_composed_arm_objects(self):
        machine = self.llvm.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for bits in (128, 384, 512):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            for dtype in ('f16', 'bf16', 'f32', 'i8', 'u8', 'i32'):
                a, b = input_tensor('a', (2, 5, 9), dtype), input_tensor('b', (1, 9, 19), dtype)
                dot = a @ b
                graph = Kernel('batch', (dot, dot.sum(-1))) if dtype in ('f16', 'bf16', 'f32') else Kernel('batch', dot + 2)
                for rows in (1, 4):
                    program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(rows, bits//16, 1), workspace_reuse=True), target)
                    VectorCEmitter().emit(program)
                    module = self.llvm.parse_assembly(VectorLLVMEmitter().emit(program))
                    module.verify()
                    module.triple, module.data_layout = 'aarch64-linux-gnu', str(machine.target_data)
                    self.assertTrue(machine.emit_object(module).startswith(b'\x7fELF'))

    def test_host_and_arm_composition_regions_and_nested_products(self):
        a, b, c = input_tensor('a', (2, 3, 5)), input_tensor('b', (5, 7)), input_tensor('c', (7, 4))
        values = dict(a=sample(a.shape, 'f32'), b=sample(b.shape, 'f32'), c=sample(c.shape, 'f32'))
        graph = Kernel('nested', nn.softmax((a @ b) @ c))
        wanted = graph.interpret(**values)
        np.testing.assert_allclose(execute_host(self.llvm, graph, values, wanted)[0], wanted[0], atol=3e-6)
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(2, 16, 1), workspace_reuse=True)
        programs = [lower_sve(graph, schedule, target)]
        branch = batch_branch.trace(a, b, input_tensor('flag', (), 'bool'))
        for flag in (False, True):
            arrays = dict(a=values['a'], b=values['b'], flag=np.array(flag))
            expected = (reference(arrays['a'], arrays['b']) + (0 if flag else 1),)
            np.testing.assert_allclose(execute_host(self.llvm, branch, arrays, expected)[0], expected[0], atol=3e-6)
        programs.append(lower_sve(branch, schedule, target))
        from examples.batched_attention import attention
        inputs = {name: sample(shape, 'f32', seed) for name, shape, seed in
                  (('q', (2, 3, 5, 16), 55), ('k', (2, 1, 7, 16), 56), ('v', (2, 1, 7, 9), 57))}
        expression = attention.trace(*(input_tensor(name, value.shape) for name, value in inputs.items()))
        scores = reference(inputs['q'], inputs['k'].swapaxes(-1, -2)) / 4
        probabilities = np.exp(scores-scores.max(-1, keepdims=True))
        probabilities /= probabilities.sum(-1, keepdims=True)
        wanted = reference(probabilities, inputs['v'])
        np.testing.assert_allclose(execute_host(self.llvm, expression, inputs, (wanted,))[0], wanted, atol=5e-6)
        programs.append(lower_sve(expression, schedule, target))
        for p in programs:
            VectorCEmitter().emit(p)
            self.llvm.parse_assembly(VectorLLVMEmitter().emit(p)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 validation required')
class NativeBatchedMatmulTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'batched-matmul'
        cls.compiler = Compiler(cache_dir=cls.root / 'kernels')
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_native_types_layouts_tails_and_guards(self):
        for dtype in ('f16', 'bf16', 'f32', 'i8', 'u8', 'i32'):
            for left, right in (SHAPES[1], SHAPES[3], SHAPES[4], SHAPES[6]):
                a, b = input_tensor('a', left, dtype), input_tensor('b', right, dtype)
                graph = Kernel('native_batch', a @ b)
                for backend in ('llvm', 'c'):
                    for rows in (1, 4):
                        schedule = Schedule(matrix_engine='sve', tile=(rows, self.target.sve_bits//16, 1), workspace_reuse=True)
                        exe = self.compiler.build(graph, schedule=schedule, backend=backend)
                        scratch = np.full(exe.workspace_bytes+128, 165, 'u1')
                        for reverse in (False, True):
                            arrays = dict(a=sample(left, dtype), b=sample(right, dtype))
                            if reverse: arrays = {k: v[..., ::-1] for k, v in arrays.items()}
                            expected = reference(**arrays)
                            guard = np.full(expected.size + 32, 37, expected.dtype)
                            output = guard[16:-16].reshape(expected.shape)
                            actual = exe(**arrays, outputs=(output,), workspace=scratch[64:-64])[0]
                            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
                            np.testing.assert_array_equal(guard[:16], 37)
                            np.testing.assert_array_equal(guard[-16:], 37)
                            np.testing.assert_array_equal(scratch[:64], 165)
                            np.testing.assert_array_equal(scratch[-64:], 165)

    def test_native_parallel_composition_and_aot(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        from unittest.mock import patch
        a, b = input_tensor('a', (3, 5, 9)), input_tensor('b', (1, 9, 19))
        graph = batch_probabilities.trace(a, b)
        values = dict(a=sample(a.shape, 'f32'), b=sample(b.shape, 'f32'))
        expected = graph.interpret(**values)
        for backend in ('llvm', 'c'):
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
                exe = self.compiler.build(graph, backend=backend, pool=pool, schedule=Schedule(
                    matrix_engine='sve', tile=(2, self.target.sve_bits//32, 1), threads=2, task_rows=2, workspace_reuse=True))
                bundle = export_bundle(exe, self.root / (backend+'-aot'))
                with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT must not compile')):
                    loaded = OperatorBundle(bundle).load(pool=pool)
                    call = loaded.prepare_launch(**values)
                    np.testing.assert_allclose(call()[0], expected[0], atol=1e-5)
                    values['a'][...] *= .5
                    np.testing.assert_allclose(call()[0], graph.interpret(**values)[0], atol=1e-5)
                    expected = graph.interpret(**values)


if __name__ == '__main__': unittest.main()
