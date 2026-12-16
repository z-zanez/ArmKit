"""Grouped expression, workspace and graph contracts; native tests are scheduled."""

import ctypes
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, KernelGroup, Schedule, input_tensor
from aks.parallel import build_parallel
from aks.runtime import Executable
from test_auto_schedule import offline_compiler, TARGET
from test_sequence import FUNCTION
import test_stages


def matrix(name, m, n, k, dtype='f32'):
    a, b = input_tensor('a', (m, k), dtype), input_tensor('b', (k, n), dtype)
    return Kernel(name, a @ b)


def native_fixture():
    from test_sme_batch import sample
    kernels, arrays, schedules = [], [], []
    for i, (dtype, shape) in enumerate((('f32', (17, 33, 19)), ('i8', (33, 17, 7)),
                                        ('f16', (1, 65, 5)), ('bf16', (2, 9, 13)),
                                        ('f32', (0, 3, 4)), ('f32', (2, 3, 0)))):
        m, n, k = shape
        kernels.append(matrix('group_'+dtype, m, n, k, dtype))
        arrays.append(dict(a=sample((m, k), dtype, 701+i)[:, ::-1], b=sample((k, n), dtype, 711+i)))
        schedules.append(Schedule(matrix_engine='sme', output_layout='strided',
            bf16_mode='sme-standard' if dtype == 'bf16' else 'strict',
            threads=2 if i % 2 else 1, task_rows=16 if i % 2 else 0, shared_packing=bool(i % 2)))
    return KernelGroup('heterogeneous', kernels), tuple(arrays), tuple(schedules)


def array_at(pointer, shape, dtype, strides):
    dtype = np.dtype(dtype)
    steps = [(n-1)*s for n, s in zip(shape, strides)]
    low = sum(min(0, s) for s in steps) if math.prod(shape) else 0
    high = sum(max(0, s) for s in steps)+dtype.itemsize if math.prod(shape) else 0
    storage = (ctypes.c_char * max(1, high-low)).from_address(pointer+low)
    return np.ndarray(shape, dtype=dtype, buffer=storage, offset=-low, strides=strides)


class GroupTests(unittest.TestCase):
    def setUp(self):
        fixture = test_stages.StageTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.pool = fixture, fixture.pool
        self.pool.cpus, self.pool.target = (0, 1), TARGET
        self.compiler = offline_compiler()
        self.compiled, self.errors = [], []
        self.compiler.build = self.build

    def build(self, kernel, *, schedule, backend, target, pool=None):
        if schedule.threads > 1:
            return build_parallel(self.compiler, kernel, backend, schedule, target, pool)
        self.compiled.append((kernel.digest, schedule, backend))
        exe = Executable.__new__(Executable)
        exe._resolver = None
        exe.kernel = kernel
        exe.library = Path('synthetic-reference-only.so')
        exe.workspace_bytes = self.compiler.inspect(kernel, schedule=schedule, backend=backend,
                                                     target=target).workspace_bytes
        exe.metadata = {'metadata': {'abi': 3 if schedule.output_layout == 'strided' else 2,
                                    'schedule': schedule.to_dict()}}
        exe._check_target = lambda current=None: None
        def run(inputs, outputs, strides, workspace):
            try:
                values, offset = {}, 0
                for i, node in enumerate(kernel.inputs):
                    steps = tuple(strides[offset+j]*np.dtype(node.dtype.numpy_name).itemsize
                                  for j in range(len(node.shape)))
                    values[node.attr('name')] = array_at(inputs[i], node.shape, node.dtype.numpy_name, steps)
                    offset += len(node.shape)
                results = kernel.interpret(**values)
                for i, (node, value) in enumerate(zip(kernel.outputs, results)):
                    if schedule.output_layout == 'strided':
                        steps = tuple(strides[offset+j]*np.dtype(node.dtype.numpy_name).itemsize
                                      for j in range(len(node.shape)))
                        offset += len(node.shape)
                    else: steps = np.empty(node.shape, node.dtype.numpy_name).strides
                    array_at(outputs[i], node.shape, node.dtype.numpy_name, steps)[...] = value
                return 0
            except Exception as exc:
                self.errors.append(exc)
                return 19
        exe._call = FUNCTION(run)
        return exe

    def test_symbolic_members_bind_independently_and_serialize(self):
        template = matrix('gemm', 'M', 'N', 'K')
        group = KernelGroup('experts', (template, template))
        arrays = (dict(a=np.ones((3, 5), 'f4'), b=np.ones((5, 7), 'f4')),
                  dict(a=np.ones((9, 2), 'f4'), b=np.ones((2, 4), 'f4')))
        bound = group.bind(arrays)
        self.assertFalse(group.is_concrete)
        self.assertTrue(bound.is_concrete)
        self.assertEqual([k.outputs[0].shape for k in bound.kernels], [(3, 7), (9, 4)])
        self.assertEqual(KernelGroup.from_json(group.to_json()).digest, group.digest)
        self.assertNotEqual(bound.digest, group.digest)
        for actual, values in zip(group.interpret(arrays), arrays):
            np.testing.assert_array_equal(actual[0], values['a'] @ values['b'])
        for data in ([], {}, dict(format='aks-kernel-group', version=True, name='x', kernels=[])):
            with self.assertRaises(ValueError): KernelGroup.from_json(json.dumps(data))
        with self.assertRaises(TypeError): KernelGroup('bad', (object(),))
        with self.assertRaises(ValueError): KernelGroup('bad name', ())
        with self.assertRaises(ValueError): group.bind(arrays[:1])
        with self.assertRaises(TypeError): group.bind(arrays[0])

    def test_real_lowering_resource_accounting_and_preflight(self):
        group = KernelGroup('mixed', (matrix('a', 17, 33, 19), matrix('b', 33, 17, 7, 'i8')))
        base = Schedule(matrix_engine='sme', pack_rhs=True)
        schedules = (base, replace(base, pack_rhs=False, threads=2, task_rows=16))
        with patch('subprocess.run', side_effect=AssertionError('inspection compiled')):
            estimate = self.compiler.inspect_group(group, schedules=schedules, target=TARGET, workers=2)
        self.assertEqual(estimate.members[0], self.compiler.inspect(group.kernels[0], schedule=base, target=TARGET))
        self.assertEqual(estimate.workspace_offsets[0], 0)
        self.assertEqual(estimate.workspace_offsets[1], (estimate.members[0].workspace_bytes+63)//64*64)
        self.assertEqual(estimate.workspace_bytes, sum((e.workspace_bytes+63)//64*64 for e in estimate.members))
        self.assertEqual(estimate.task_count, sum(e.task_count for e in estimate.members))
        self.assertFalse(estimate.to_dict()['measured'])
        with self.assertRaises(ValueError): replace(estimate, workspace_bytes=estimate.workspace_bytes+1)
        with self.assertRaises(ValueError): replace(estimate, workers=True)
        with self.assertRaisesRegex(ValueError, 'workspace_limit'):
            self.compiler.build_group(group, schedules=schedules, pool=self.pool, workspace_limit=0)
        self.assertFalse(self.compiled)
        for options in (dict(schedules=()), dict(schedules=replace(base, threads=4)), dict(workspace_limit=True)):
            with self.assertRaises(ValueError): self.compiler.build_group(group, pool=self.pool, **options)
        with self.assertRaisesRegex(ValueError, 'symbolic'):
            self.compiler.build_group(KernelGroup('symbolic', (matrix('x', 'M', 'N', 'K'),)), pool=self.pool)
        self.assertFalse(self.compiled)

    def test_mixed_matmul_fusion_one_dispatch_mutation_and_rebinding(self):
        a, b = input_tensor('a', (3, 5)), input_tensor('b', (5, 7))
        first = Kernel('fused', ((a @ b + 1).relu(), a @ b * 2))
        second = matrix('integer', 2, 4, 3, 'i8')
        group = KernelGroup('mixed', (first, second))
        arrays = (dict(a=np.arange(15, dtype='f4').reshape(3, 5)[:, ::-1], b=np.ones((5, 7), 'f4')),
                  dict(a=np.ones((2, 3), 'i1'), b=np.ones((3, 4), 'i1')))
        exe = self.compiler.build_group(group, pool=self.pool)
        program = exe.prepare(arrays)
        self.assertEqual(program.dependency_plan.stages, ((0, 1),))
        with patch.object(self.pool, 'prepare_graph', side_effect=AssertionError('replanning')):
            for _ in range(3):
                arrays[0]['a'][...] += 1
                output = program()
                expected = arrays[0]['a'] @ arrays[0]['b']
                np.testing.assert_array_equal(output[0][0], np.maximum(expected+1, 0))
                np.testing.assert_array_equal(output[0][1], expected*2)
                np.testing.assert_array_equal(output[1][0], 3)
        self.assertEqual(len(self.fixture.dispatches), 3)
        self.assertFalse(self.errors)
        fresh = tuple({k: v.copy() for k, v in item.items()} for item in arrays)
        fresh[0]['a'][...] = 0
        second_program = exe.prepare(fresh)
        self.assertIsNot(second_program.outputs[0][0], program.outputs[0][0])
        np.testing.assert_array_equal(second_program()[0][0], 1)

    def test_shared_inputs_and_conflicting_output_order(self):
        group = KernelGroup('duplicates', (matrix('same', 3, 3, 3),)*2)
        exe = self.compiler.build_group(group, pool=self.pool)
        self.assertEqual(len(self.compiled), 1)
        self.assertIs(exe.children[0], exe.children[1])
        a, b = np.ones((3, 3), 'f4'), np.eye(3, dtype='f4')*2
        independent = exe.prepare((dict(a=a, b=b),)*2)
        self.assertFalse(independent.dependency_plan.edges)
        result = np.empty_like(a)
        ordered = exe.prepare((dict(a=a, b=b), dict(a=result, b=b)),
                              outputs=((result,), (np.empty_like(a),)))
        self.assertEqual(ordered.dependency_plan.stages, ((0,), (1,)))
        np.testing.assert_array_equal(ordered()[1][0], 4)
        overwritten = exe.prepare((dict(a=a, b=b), dict(a=a, b=b)), outputs=((result,), (result,)))
        self.assertIn('write-after-write', overwritten.dependency_plan.edges[0].reasons)
        overwritten()
        with self.assertRaisesRegex(ValueError, 'cycle'):
            exe.prepare((dict(a=a, b=b),)*2, dependencies=((0, 1), (1, 0)))

    def test_workspace_parent_guard_budget_and_cross_group_overlap(self):
        group = KernelGroup('packed', (matrix('pack', 3, 3, 3),)*2)
        exe = self.compiler.build_group(group, schedules=Schedule(matrix_engine='sme', pack_rhs=True), pool=self.pool)
        arrays = (dict(a=np.ones((3, 3), 'f4'), b=np.ones((3, 3), 'f4')),)*2
        scratch = np.empty(exe.workspace_bytes, 'u1')
        program = exe.prepare(arrays, workspace=scratch)
        self.assertTrue(any(a is scratch for a in program._buffers))
        self.assertFalse(np.shares_memory(program.original_calls[0].workspace, program.original_calls[1].workspace))
        scratch.shape = (1, scratch.size)
        with self.assertRaisesRegex(ValueError, 'metadata'): program()
        scratch.shape = (-1,)
        program()
        with self.assertRaises(ValueError): exe.prepare(arrays, workspace=scratch[:-1])
        overlap = scratch[:36].view('f4').reshape(3, 3)
        with self.assertRaisesRegex(ValueError, 'workspace'):
            exe.prepare((arrays[0], dict(a=overlap, b=arrays[0]['b'])), workspace=scratch)
        with self.assertRaises(ValueError): exe.prepare(arrays, outputs=(None,))

    def test_partitioned_members_share_one_pool_and_guard_output_views(self):
        group = KernelGroup('parallel', (matrix('first', 17, 9, 7), matrix('second', 5, 3, 4)))
        base = Schedule(output_layout='strided')
        schedules = (replace(base, threads=2, task_rows=8), base)
        exe = self.compiler.build_group(group, schedules=schedules, pool=self.pool)
        arrays = (dict(a=np.ones((17, 7), 'f4'), b=np.ones((7, 9), 'f4')),
                  dict(a=np.ones((5, 4), 'f4'), b=np.ones((4, 3), 'f4')))
        guarded = [np.full((17, 18), -7, 'f4'), np.full((5, 6), -7, 'f4')]
        outputs = tuple((g[:, ::-2],) for g in guarded)
        program = exe.prepare(arrays, outputs=outputs, policy='dynamic')
        result = program()
        np.testing.assert_array_equal(result[0][0], 7)
        np.testing.assert_array_equal(result[1][0], 4)
        for guard in guarded: np.testing.assert_array_equal(guard[:, ::2], -7)
        self.assertEqual(len(self.fixture.dispatches), 1)
        self.assertEqual(sum(n for n, _ in self.fixture.dispatches[0]), exe.estimate.task_count)
        self.pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'): program()

    def test_native_metadata_guard_includes_workspace_parent(self):
        from aks.runtime import PreparedCall
        self.pool.compiler = self.compiler
        group = KernelGroup('native_guard', (matrix('packed', 3, 3, 3),))
        exe = self.compiler.build_group(group, schedules=Schedule(matrix_engine='sme', pack_rhs=True), pool=self.pool)
        arrays = (dict(a=np.ones((3, 3), 'f4'), b=np.ones((3, 3), 'f4')),)
        workspace = np.empty(exe.workspace_bytes, 'u1')
        captured = []
        def make_guard(compiler, buffers):
            captured.append(tuple(buffers))
            signatures = tuple(PreparedCall._signature(a) for a in buffers)
            def check():
                if tuple(PreparedCall._signature(a) for a in buffers) != signatures:
                    raise ValueError('metadata changed')
            return check
        with patch('aks.buffer_guard.prepare_native_guard', side_effect=make_guard):
            program = exe.prepare(arrays, workspace=workspace, buffer_checks='native')
        self.assertEqual(len(captured), 2)
        self.assertTrue(any(a is workspace for a in captured[-1]))
        workspace.shape = (1, workspace.size)
        with self.assertRaisesRegex(ValueError, 'metadata'): program()
        workspace.shape = (-1,)
        program()

    def test_empty_groups_and_empty_member_dimensions(self):
        empty = KernelGroup('empty', ())
        exe = self.compiler.build_group(empty, pool=self.pool)
        self.assertEqual(exe.estimate.task_count, 0)
        self.assertEqual(exe.prepare(())(), ())
        group = KernelGroup('zero', (matrix('zero_m', 0, 3, 4), matrix('zero_k', 2, 3, 0)))
        arrays = (dict(a=np.empty((0, 4), 'f4'), b=np.ones((4, 3), 'f4')),
                  dict(a=np.empty((2, 0), 'f4'), b=np.empty((0, 3), 'f4')))
        outputs = self.compiler.build_group(group, pool=self.pool).prepare(arrays)()
        self.assertEqual(outputs[0][0].shape, (0, 3))
        np.testing.assert_array_equal(outputs[1][0], 0)

    def test_shared_packing_and_ready_graph_keep_native_stage_dependencies(self):
        from aks.group import GroupedExecutable
        from test_ready_graph import ReadyGraphTests
        fixture = ReadyGraphTests()
        self.addCleanup(fixture.doCleanups)
        _, pool, state, managed, original = fixture.fixture()
        group = KernelGroup('shared', (managed.kernel, managed.kernel))
        estimate = self.compiler.inspect_group(group, schedules=managed.schedule, target=TARGET, workers=2)
        exe = GroupedExecutable(group, (managed, managed), (managed.schedule,)*2, pool, estimate)
        arrays = dict(zip(('a', 'b'), original.inputs))
        program = exe.prepare((arrays, arrays), policy='ready')
        self.assertEqual(program.dependency_plan.stages, ((0, 1),))
        # Each member keeps its own region dependencies without a cross-member
        # barrier: three row consumers share B, but wait on separate A panels.
        self.assertEqual([deps for _, deps in state['graphs'][1]],
                         [(), (), (), (), (0, 1), (1, 2), (1, 3),
                          (), (), (), (), (7, 8), (8, 9), (8, 10)])
        self.assertEqual(sum(len(tasks) for tasks, _ in state['graphs'][1]), exe.estimate.task_count)
        for _ in range(2): program()
        self.assertEqual(len(state['graphs']), 1)

    def test_example_expressions_and_resources_lower_without_execution(self):
        from examples.grouped_gemm import fixture
        group, arrays, schedules = fixture()
        for actual, values in zip(group.interpret(arrays), arrays):
            expected = np.maximum(values['a'].astype('f8') @ values['b'].astype('f8') + values['bias'], 0)
            np.testing.assert_allclose(actual[0], expected, rtol=3e-5, atol=3e-5)
        self.assertIs(arrays[0]['b'], arrays[2]['b'])
        for backend in ('llvm', 'c'):
            estimate = self.compiler.inspect_group(group.bind(arrays), schedules=schedules,
                                                   target=TARGET, backend=backend, workers=2)
            self.assertEqual(len(estimate.members), 3)
            self.assertGreater(estimate.task_count, 3)

    def test_scheduled_mixed_precision_fixture_lowers_on_both_backends(self):
        group, arrays, schedules = native_fixture()
        self.assertEqual(group.bind(arrays).digest, group.digest)
        for backend in ('llvm', 'c'):
            with patch('subprocess.run', side_effect=AssertionError('offline compilation')):
                estimate = self.compiler.inspect_group(group, schedules=schedules, backend=backend,
                                                       target=TARGET, workers=2)
            self.assertEqual(len(estimate.members), 6)
            self.assertEqual(estimate.members[-2].workspace_bytes, 0)
            self.assertEqual(estimate.members[-1].workspace_bytes, 0)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled LX2 grouped GEMM validation required')
class NativeGroupTests(unittest.TestCase):
    def test_heterogeneous_matrices_policies_and_compiler_free_aot(self):
        from aks import CpuTopology, ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from test_sme_batch import reference
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'grouped-gemm'
            compiler = Compiler(cache_dir=root/'kernels')
            group, arrays, schedules = native_fixture()
            kernels = group.kernels
            pristine = tuple({name: value.copy() for name, value in values.items()} for values in arrays)
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    exe = compiler.build_group(group, pool=pool, backend=backend, schedules=schedules)
                    for policy in ('auto', 'static', 'dynamic', 'caller', 'ready'):
                        for values, original in zip(arrays, pristine):
                            for name, value in values.items(): value[...] = original[name]
                        guards = [np.full((k.outputs[0].shape[0], k.outputs[0].shape[1]*2), 37,
                                          k.outputs[0].dtype.numpy_name) for k in kernels]
                        outputs = tuple((g[:, ::-2],) for g in guards)
                        workspace = np.empty(exe.workspace_bytes, 'u1')
                        program = exe.prepare(arrays, outputs=outputs, workspace=workspace, policy=policy,
                                              buffer_checks='native', dispatch='native')
                        for changed in (False, True):
                            if changed:
                                for values in arrays: values['a'][...] = 0
                            result = program()
                            for output, values, guard in zip(result, arrays, guards):
                                np.testing.assert_allclose(output[0], reference(**values), rtol=3e-4, atol=3e-4)
                                np.testing.assert_array_equal(guard[:, ::2], 37)
                        workspace.shape = (1, workspace.size)
                        with self.assertRaisesRegex(ValueError, 'metadata'): program()
                        workspace.shape = (-1,)
                        bindings = {f'g{i}_{name}': value for i, values in enumerate(arrays) for name, value in values.items()}
                        bindings.update({f'g{i}_output': value[0] for i, value in enumerate(outputs)})
                        directory = export_program(program, root/f'{backend}-{policy}', bindings=bindings)
                        with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT compilation')):
                            with ProgramBundle(directory).prepare(bindings, pool=pool,
                                    buffer_checks='native', dispatch='native') as loaded:
                                for values in arrays: values['a'][...] = 1
                                loaded()
                                for output, values in zip(outputs, arrays):
                                    np.testing.assert_allclose(output[0], reference(**values), rtol=3e-4, atol=3e-4)


if __name__ == '__main__': unittest.main()
