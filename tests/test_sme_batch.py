"""Batch address/lifetime proofs plus optional native SME execution."""

from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, plan_schedules
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction, lower
from aks.preparation import validate_preparations
from aks.sme_batch import BatchLowerer, _INPUT_ADDRESS, slice_graph, wrap_batch
from aks.sme_outline import ordinary_driver, stream_regions, tile_regions
from test_auto_schedule import offline_compiler
from test_batched_matmul import SHAPES, reference, sample
from test_ordering_llvm import execute_host
from test_preparation import TARGET


def graph(dtype='f32', prefix=((2, 1), (1, 3)), epilogue=False):
    a = input_tensor('a', prefix[0] + (17, 19), dtype)
    b = input_tensor('b', prefix[1] + (19, 33), dtype)
    value = a @ b
    if epilogue: value = value.cast('f32') + input_tensor('bias', (2, 3, 1, 33))
    return Kernel('batch_sme', value)


def schedules(dtype):
    base = Schedule(matrix_engine='sme', bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
    yield base
    yield replace(base, outline_tiles=True)
    yield replace(base, output_layout='strided', workspace_reuse=True)
    if dtype == 'f32':
        yield replace(base, pack_rhs=True, za_pack=True)
        yield replace(base, pack_rhs=True, za_pack=True, streaming_packing=True)
    else:
        yield replace(base, panel_columns=32)
        yield replace(base, panel_rows=16)
        yield replace(base, cache_block=(32, 64, 32))
        yield replace(base, k_pipeline=True, za_export_rows=2)
        if dtype != 'i8': yield replace(base, direct_rhs=True, za_pack=True)


class SMEBatchTests(unittest.TestCase):
    def test_preparation_depth_reuse_workspace_and_closed_regions(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for prefix in (((2, 1), (1, 3)), ((2, 3), ()), ((), (2, 3))):
                kernel = graph(dtype, prefix)
                for schedule in schedules(dtype):
                    with self.subTest(dtype=dtype, prefix=prefix, schedule=schedule):
                        p = lower_sme(kernel, schedule, TARGET)
                        validate_preparations(p)
                        self.assertTrue(ordinary_driver(p))
                        self.assertTrue(stream_regions(p))
                        child, _ = slice_graph(kernel)
                        matrix = lower_sme(child, replace(schedule, output_layout='contiguous'), TARGET)
                        self.assertEqual(p.workspace_bytes, matrix.workspace_bytes)
                        for row in p.workspace_plan['batch_preparations']:
                            self.assertEqual(row['executions'], np.prod(kernel.outputs[0].shape[:row['batch_depth']]))
                        if prefix[1] == () and not schedule.panel_columns and not schedule.direct_rhs:
                            self.assertTrue(any(row['batch_depth'] == 0 for row in p.workspace_plan['batch_preparations']))
                        for emitter in (ArmCEmitter, ArmLLVMEmitter):
                            source = emitter().emit(p)
                            self.assertNotIn('cblas', source)
                        if schedule.outline_tiles: self.assertTrue(tile_regions(p))
        p = lower_sme(graph('i8'), Schedule(matrix_engine='sme'), TARGET)
        self.assertEqual([r['batch_depth'] for r in p.workspace_plan['batch_preparations']], [1, 2])
        self.assertEqual([r['executions'] for r in p.workspace_plan['batch_preparations']], [2, 6])

    def test_address_units_views_and_strides(self):
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            raw = sample((3, 2, 19, 17), dtype)
            a = input_tensor('a', raw.shape, dtype)
            view = a.transpose(1, 0, 3, 2)[:, ::-1, ::-1, :]
            b = input_tensor('b', (19, 33), dtype)
            kernel = Kernel('views', view @ b)
            child, bindings = slice_graph(kernel)
            l = BatchLowerer(kernel, Schedule())
            l.bindings = bindings
            binding = next(x for x in bindings if x.view is view)
            slot = bindings.index(binding)
            arrays = {'a': raw, 'b': sample(b.shape, dtype)}
            strides = [step//array.itemsize for node in kernel.inputs
                       for array in (arrays[node.attr('name')],) for step in array.strides]
            actual_view = raw.transpose(1, 0, 3, 2)[:, ::-1, ::-1, :]
            expected = (actual_view[1, 2:].ctypes.data-raw.ctypes.data)//raw.itemsize
            for operation, (position, byte_address) in _INPUT_ADDRESS.items():
                body = []
                coordinates = tuple(l.const(body, index) for index in (1, 2))
                args = tuple(l.const(body, 6) for _ in range(max(position+1, 3)))
                attrs = {'input': slot}
                if operation == 'arm_gather':
                    with self.assertRaisesRegex(NotImplementedError, 'affine source base'):
                        l.rewrite([Instruction(operation, l.value('i32'), args, attrs)], coordinates)
                    attrs['affine_view'] = True
                rewritten = l.rewrite([Instruction(operation, l.value('i32'), args, attrs)], coordinates)
                values = {}
                for ins in body + rewritten[:-1]:
                    v = [values[a.name] for a in ins.args]
                    if ins.op == 'constant': value = ins.attrs['value']
                    elif ins.op == 'stride': value = strides[ins.attrs['slot']]
                    elif ins.op == 'add': value = v[0]+v[1]
                    elif ins.op == 'mul': value = v[0]*v[1]
                    else: raise AssertionError(ins.op)
                    values[ins.result.name] = value
                self.assertEqual(values[rewritten[-1].args[position].name],
                                 6 + expected * (raw.itemsize if byte_address else 1))

    def test_discovery_metadata_and_shared_parallel_plans(self):
        from aks.partition import partition
        from aks.preparation import plan_preparations
        compiler = offline_compiler()
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            kernel = graph(dtype, ((2, 3), ()))
            base = next(schedules(dtype))
            for backend in ('llvm', 'c'):
                _, _, metadata = compiler._source(kernel, backend, base, TARGET)
                capability = {'f32': 'sme-f32f32', 'i8': 'sme-i8i32', 'f16': 'sme-f16f32', 'bf16': 'sme-b16f32'}[dtype]
                self.assertIn(capability, metadata['target']['features'])
            plan = plan_schedules(kernel, compiler=compiler, target=TARGET, bf16_mode=base.bf16_mode)
            self.assertTrue(any(c.schedule.matrix_engine == 'sme' for c in plan.configurations))
            schedule = replace(base, threads=2, task_rows=1, shared_packing=True)
            tasks = partition(kernel, schedule)
            programs = tuple(lower_sme(t.kernel, schedule.child_schedule(), TARGET) for t in tasks.tasks)
            report = plan_preparations(tasks, programs).to_dict()
            self.assertTrue(report)
            compiler.inspect(kernel, backend='llvm', schedule=schedule, target=TARGET)

    def test_validation_empty_and_epilogues(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for schedule in schedules(dtype):
                for left, right in SHAPES[-4:]:
                    a, b = input_tensor('a', left, dtype), input_tensor('b', right, dtype)
                    p = lower_sme(Kernel('empty', a @ b), schedule, TARGET)
                    for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(p)
                    if not np.prod(p.kernel.outputs[0].shape): self.assertEqual(p.workspace_bytes, 0)
                p = lower_sme(graph(dtype, epilogue=True), schedule, TARGET)
                validate_preparations(p)
                for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(p)
        from aks import nn
        a, b = input_tensor('a', (2, 17, 19)), input_tensor('b', (19, 33))
        with self.assertRaises(NotImplementedError):
            lower_sme(Kernel('softmax', nn.softmax(a @ b)), Schedule(matrix_engine='sme'), TARGET)
        with self.assertRaises(NotImplementedError):
            lower_sme(Kernel('multiple', (a @ b, a @ b)), Schedule(matrix_engine='sme'), TARGET)
        child, bindings = slice_graph(Kernel('batch', a @ b))
        schedule = Schedule(matrix_engine='sme', za_pack=True, streaming_packing=True)
        matrix = lower_sme(child, schedule, TARGET)
        invalid = replace(matrix, setup=[Instruction('pack_load4')])
        with self.assertRaisesRegex(ValueError, 'non-streaming vector'):
            wrap_batch(Kernel('batch', a @ b), schedule, TARGET, bindings, invalid)
        from examples.batched_sme import fused_batch
        expression = fused_batch.trace(a, b, input_tensor('bias', (33,)))
        p = lower_sme(expression, Schedule(matrix_engine='sme', outline_tiles=True), TARGET)
        self.assertTrue(expression.has_sources)
        region = stream_regions(p)[0]
        tile = tile_regions(p)[0]
        invalid = replace(tile, args=tile.args + tile.args[:1])
        with self.assertRaises(ValueError):
            stream_regions(replace(p, setup=[], body=[replace(region, body=[invalid])]))


@unittest.skipUnless(importlib.util.find_spec('llvmlite'), 'optional LLVM required')
class SMEBatchLLVMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from llvmlite import binding as llvm
        cls.llvm = llvm
        llvm.initialize_all_targets()
        llvm.initialize_all_asmprinters()

    def test_rebased_matrix_loops_execute_on_host(self):
        def inline(block):
            result = []
            for ins in block:
                if ins.op == 'arm_stream': result.extend(inline(ins.body))
                else: result.append(replace(ins, body=inline(ins.body)))
            return result
        for dtype in ('f32', 'bf16', 'i8'):
            for left, right in SHAPES:
                a, b = input_tensor('a', left, dtype), input_tensor('b', right, dtype)
                kernel = Kernel('binding', a @ b)
                child, bindings = slice_graph(kernel)
                p = wrap_batch(kernel, Schedule(matrix_engine='sme'), TARGET, bindings, lower(child, Schedule()))
                p = replace(p, body=inline(p.body))
                for reverse in (False, True):
                    arrays = dict(a=sample(left, dtype), b=sample(right, dtype))
                    if reverse: arrays = {name: value[..., ::-1] for name, value in arrays.items()}
                    expected = (reference(**arrays),)
                    with patch('test_ordering_llvm.lower', return_value=p):
                        actual = execute_host(self.llvm, kernel, arrays, expected)[0]
                    np.testing.assert_allclose(actual, expected[0], rtol=3e-6, atol=3e-6)

    def test_sme_ir_verifies_all_types_and_packing_options(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for schedule in schedules(dtype):
                for prefix in (((2, 1), (1, 3)), ((2, 3), ())):
                    p = lower_sme(graph(dtype, prefix, epilogue=True), schedule, TARGET)
                    module = self.llvm.parse_assembly(ArmLLVMEmitter().emit(p))
                    module.verify()

    def test_transposed_sliced_operands_and_batch_epilogue_execute(self):
        a, b = input_tensor('a', (3, 2, 5, 7)), input_tensor('b', (3, 1, 11, 5))
        bias = input_tensor('bias', (1, 2, 1, 11))
        left = a.transpose(0, 1, 3, 2)[::-1, :, ::-1, :]
        right = b.transpose(0, 1, 3, 2)[:, :, :, ::-1]
        kernel = Kernel('views', (left @ right) + bias)
        child, bindings = slice_graph(kernel)
        p = wrap_batch(kernel, Schedule(matrix_engine='sme'), TARGET, bindings, lower(child, Schedule()))
        def inline(block):
            result = []
            for ins in block:
                if ins.op == 'arm_stream': result.extend(inline(ins.body))
                else: result.append(replace(ins, body=inline(ins.body)))
            return result
        p = replace(p, body=inline(p.body))
        arrays = {n.attr('name'): sample(n.shape, 'f32', i+71) for i, n in enumerate(kernel.inputs)}
        expected = (reference(arrays['a'].transpose(0, 1, 3, 2)[::-1, :, ::-1, :],
                              arrays['b'].transpose(0, 1, 3, 2)[:, :, :, ::-1]) + arrays['bias'],)
        with patch('test_ordering_llvm.lower', return_value=p):
            actual = execute_host(self.llvm, kernel, arrays, expected)
        np.testing.assert_allclose(actual[0], expected[0], rtol=3e-6, atol=3e-6)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled LX2 SME validation required')
class NativeSMEBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks import Target
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'sme-batch'
        cls.compiler = Compiler(cache_dir=cls.root/'kernels')
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_native_types_broadcast_layouts_and_mutation(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for prefix in (((2, 3), ()), ((2, 1), (1, 3))):
                kernel = graph(dtype, prefix)
                for backend in ('c', 'llvm'):
                    for schedule in schedules(dtype):
                        exe = self.compiler.build(kernel, backend=backend, schedule=schedule)
                        scratch = np.full(exe.workspace_bytes+128, 165, 'u1')
                        for reverse in (False, True):
                            arrays = {n.attr('name'): sample(n.shape, dtype, i+300) for i, n in enumerate(kernel.inputs)}
                            values = {n: a[..., ::-1] if reverse else a for n, a in arrays.items()}
                            expected = reference(**values)
                            guard = np.full(expected.size*2+32, 37, expected.dtype)
                            output = guard[16:16+expected.size].reshape(expected.shape)
                            if schedule.output_layout == 'strided':
                                output = guard[16:-16:2].reshape(expected.shape)[..., ::-1]
                            call = exe.prepare(**values, outputs=(output,), workspace=scratch[64:-64])
                            for changed in (False, True):
                                if changed: values['b'][...] *= 0
                                np.testing.assert_allclose(call()[0], reference(**values), rtol=3e-4, atol=3e-4)
                                np.testing.assert_array_equal(guard[:16], 37)
                                np.testing.assert_array_equal(guard[-16:], 37)
                                if schedule.output_layout == 'strided': np.testing.assert_array_equal(guard[17:-16:2], 37)
                                else: np.testing.assert_array_equal(guard[16+expected.size:], 37)
                                np.testing.assert_array_equal(scratch[:64], 165)
                                np.testing.assert_array_equal(scratch[-64:], 165)

    def test_native_parallel_shared_packing_and_aot(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        kernel = graph('f32', ((2, 3), ()))
        arrays = {n.attr('name'): sample(n.shape, 'f32', i+311) for i, n in enumerate(kernel.inputs)}
        for backend in ('c', 'llvm'):
            for shared in (False, True):
                with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
                    schedule = Schedule(matrix_engine='sme', threads=2, task_rows=1,
                                        shared_packing=shared, workspace_reuse=True)
                    exe = self.compiler.build(kernel, backend=backend, schedule=schedule, pool=pool)
                    bundle = export_bundle(exe, self.root/(backend+str(shared)))
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT must not compile')):
                        loaded = OperatorBundle(bundle).load(pool=pool)
                        np.testing.assert_allclose(loaded.prepare_launch(**arrays)()[0], reference(**arrays), rtol=3e-5, atol=3e-5)


if __name__ == '__main__': unittest.main()
