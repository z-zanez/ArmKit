import json
import os
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, block_scaled_matmul, gather, input_tensor, scatter
from aks.partition import partition


class PartitionTests(unittest.TestCase):
    def test_singleton_computed_operand_is_local_to_its_only_task(self):
        a, b = input_tensor('a', (1, 5)), input_tensor('b', (5, 7))
        arrays = dict(a=np.arange(5, dtype='f4').reshape(1, 5), b=np.ones((5, 7), 'f4'))
        plan = self.compare(Kernel('singleton_matrix', (a @ b) * 0.25), arrays)
        self.assertEqual(len(plan.tasks), 1)
        x = input_tensor('x', (3, 7))
        plan = self.compare(Kernel('singleton_reduction', x.sum(0, keepdims=True) + 1),
                            dict(x=np.arange(21, dtype='f4').reshape(3, 7)))
        self.assertEqual(len(plan.tasks), 1)
        broadcast = input_tensor('broadcast', (3, 7))
        with self.assertRaisesRegex(NotImplementedError, 'shared computed'):
            partition(Kernel('still_shared', (a @ b) + broadcast), Schedule(threads=2))

    def test_caller_partition_and_roundtrip(self):
        schedule = Schedule(threads=4, task_policy='caller')
        self.assertEqual(Schedule(**schedule.to_dict()), schedule)
        for size in (0, 1, 17, 128):
            x = input_tensor('x', (size, 7))
            plan = partition(Kernel('caller_parts', x + 1), schedule)
            self.assertEqual([(t.start, t.stop) for t in plan.tasks], [(0, size)])
        x = input_tensor('x', (17, 7))
        plan = partition(Kernel('caller_explicit', x + 1),
                         Schedule(threads=4, task_policy='caller', task_rows=6))
        self.assertEqual([(t.start, t.stop) for t in plan.tasks], [(0, 6), (6, 12), (12, 17)])

    def compare(self, kernel, arrays, rows=3):
        plan = partition(kernel, Schedule(threads=2, task_rows=rows))
        pieces = [[] for _ in kernel.outputs]
        for task in plan.tasks:
            bound = task.bind(arrays)
            for value in bound.values():
                self.assertTrue(value.size == 0 or any(np.shares_memory(value, a) for a in arrays.values()))
            for pieces_out, value in zip(pieces, task.kernel.interpret(**bound)):
                pieces_out.append(value)
        for actual, expected in zip(pieces, kernel.interpret(**arrays)):
            np.testing.assert_array_equal(np.concatenate(actual, axis=0), expected)
        json.dumps(plan.to_dict())
        return plan

    def test_schedule_controls(self):
        for kwargs in ({'task_rows': 3}, {'task_policy': 'static'},
                       {'threads': 2, 'task_rows': True}, {'threads': 2, 'task_rows': -1},
                       {'threads': 2, 'task_policy': 'random'}):
            with self.assertRaises(ValueError): Schedule(**kwargs)
        schedule = Schedule(threads=2, task_rows=3, task_policy='static')
        self.assertEqual(Schedule(**schedule.to_dict()), schedule)

    def test_sve_children_lower_with_explicit_vector_tiles(self):
        from dataclasses import replace
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        x = input_tensor('x', (11, 7))
        for bits in (128, 256, 512, 1024):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = Schedule(threads=2, task_rows=3, matrix_engine='sve', tile=(1, bits // 16, 1))
            for output in (x * 2, x / (x.abs().max(1, keepdims=True) + 1)):
                plan = partition(Kernel('sve_parts', output), schedule)
                serial = replace(schedule, threads=1, task_rows=0)
                for task in plan.tasks:
                    program = lower_sve(task.kernel, serial, target)
                    for emitter in (VectorCEmitter(), VectorLLVMEmitter()):
                        self.assertIn('aks_kernel', emitter.emit(program))

    def test_pointwise_broadcast_multiple_outputs(self):
        x, bias = input_tensor('x', (11, 7)), input_tensor('bias', (7,))
        plan = self.compare(Kernel('point', (x + bias, (x * 2).sum(1, keepdims=True))),
            {'x': np.arange(77, dtype=np.float32).reshape(11, 7), 'bias': np.ones(7, np.float32)})
        self.assertEqual(len({t.kernel.digest for t in plan.tasks}), 2)
        self.assertEqual([(t.start, t.stop) for t in plan.tasks], [(0, 3), (3, 6), (6, 9), (9, 11)])

    def test_transposed_and_indexed_views(self):
        x = input_tensor('x', (7, 23))
        values = np.arange(161, dtype=np.float32).reshape(7, 23)[:, ::-1]
        y = x[:, 1::2].T
        self.compare(Kernel('view', y / (y.abs().max(1, keepdims=True) + 1)), {'x': values})
        self.compare(Kernel('computed', (x + 1).T), {'x': values})
        self.compare(Kernel('scalar_view', y + x[1, 2]), {'x': values})

    def test_reduction_retained_axes(self):
        x = input_tensor('x', (4, 11, 7))
        values = np.arange(308, dtype=np.float32).reshape(4, 11, 7)
        for keep in (False, True):
            result = x.sum(0, keepdims=keep)
            if keep: result = result.transpose(1, 0, 2)
            self.compare(Kernel('reduce', result), {'x': values})

    def test_zero_dimensional_views_keep_live_storage(self):
        x, scalar = input_tensor('x', (7, 3)), input_tensor('scalar', ())
        values, scale = np.ones((7, 3), np.float32), np.array(2, np.float32)
        plan = self.compare(Kernel('scalar_binding', x * scalar[()]), {'x': values, 'scalar': scale})
        bound = plan.tasks[0].bind({'x': values, 'scalar': scale})
        scale[...] = 5
        np.testing.assert_array_equal(plan.tasks[0].kernel.interpret(**bound)[0], 5)

    def test_binding_never_reads_scalar_input_values(self):
        class NoScalarRead(np.ndarray):
            def __getitem__(self, key):
                if isinstance(key, tuple) and all(type(i) is int for i in key):
                    raise AssertionError('binding must not read scalar values')
                return super().__getitem__(key)
        x = input_tensor('x', (7, 3))
        values = np.ones((7, 3), np.float32).view(NoScalarRead)
        plan = partition(Kernel('no_reads', x + x[-1, 2]), Schedule(threads=2))
        for task in plan.tasks:
            for bound in task.bind({'x': values}).values():
                self.assertTrue(np.shares_memory(bound, values))

    def test_all_transposed_reduction_axes(self):
        import itertools
        x = input_tensor('x', (5, 7, 3))
        values = np.random.default_rng(19).standard_normal(x.shape).astype(np.float32)
        for axes in itertools.permutations(range(3)):
            transposed = (x * 2 + 1).transpose(*axes)
            for reduced in range(3):
                self.compare(Kernel('permuted_reduce', transposed.sum(reduced)), {'x': values}, rows=2)

    def test_mixed_block_dependencies_use_lcm(self):
        a, b = input_tensor('a', (13, 9), 'i8'), input_tensor('b', (9, 11), 'i8')
        sa4, sa3, sb = input_tensor('sa4', (4, 3)), input_tensor('sa3', (5, 3)), input_tensor('sb', (3, 4))
        result = (block_scaled_matmul(a, b, sa4, sb, block=(4, 3, 4)) +
                  block_scaled_matmul(a, b, sa3, sb, block=(3, 3, 4)))
        plan = partition(Kernel('mixed_blocks', result), Schedule(threads=2))
        self.assertEqual(plan.alignment, 12)
        self.assertEqual([(t.start, t.stop) for t in plan.tasks], [(0, 12), (12, 13)])
        caller = partition(Kernel('caller_blocks', result), Schedule(threads=2, task_policy='caller'))
        self.assertEqual(caller.alignment, 12)
        self.assertEqual([(t.start, t.stop) for t in caller.tasks], [(0, 13)])

    def test_bound_input_offsets_do_not_enter_child_digest(self):
        x = input_tensor('x', (12, 7))
        plan = partition(Kernel('offsets', x + 1), Schedule(threads=2, task_rows=3))
        self.assertEqual(len({t.kernel.digest for t in plan.tasks}), 1)
        for task in plan.tasks:
            self.assertEqual(task.kernel.inputs[0].shape, (3, 7))
            self.assertEqual(task.bindings[0].start, task.start)

    def test_reshape_dependency_alignment(self):
        x = input_tensor('x', (6, 10))
        y = (x + 1).reshape(15, 4)
        plan = self.compare(Kernel('reshape', y), {'x': np.arange(60, dtype=np.float32).reshape(6, 10)}, rows=5)
        self.assertEqual(plan.alignment, 5)
        with self.assertRaisesRegex(ValueError, 'alignment 5'):
            partition(Kernel('reshape', y), Schedule(threads=2, task_rows=3))

    def test_matmul_and_same_input_two_roles(self):
        a = input_tensor('a', (11, 11))
        values = np.arange(121, dtype=np.float32).reshape(11, 11) / 32
        self.compare(Kernel('square', a @ a), {'a': values})
        self.compare(Kernel('transpose_product', (a @ a).T), {'a': values})

    def test_grouped_scale_alignment_and_tail(self):
        a, b = input_tensor('a', (13, 9), 'i8'), input_tensor('b', (9, 11), 'i8')
        sa, sb = input_tensor('sa', (4, 3)), input_tensor('sb', (3, 4))
        result = block_scaled_matmul(a, b, sa, sb, block=(4, 3, 4))
        arrays = {'a': np.arange(117, dtype=np.int8).reshape(13, 9),
                  'b': np.arange(99, dtype=np.int8).reshape(9, 11),
                  'sa': np.arange(12, dtype=np.float32).reshape(4, 3) / 32,
                  'sb': np.arange(12, dtype=np.float32).reshape(3, 4) / 16}
        self.assertEqual(self.compare(Kernel('scaled', result), arrays, 8).alignment, 4)
        self.assertEqual(self.compare(Kernel('scaled_transposed', result.T), arrays, 6).alignment, 3)

    def test_gather_partition_indices_not_source(self):
        source, indices = input_tensor('s', (9,)), input_tensor('i', (11, 3), 'i32')
        self.compare(Kernel('lookup', gather(source, indices, mask=indices > 0, other=-2)),
                     {'s': np.arange(9, dtype=np.float32)[::-1],
                      'i': np.arange(-10, 23, dtype=np.int32).reshape(11, 3)})

    def test_empty_and_small_output(self):
        for size in (0, 1, 2):
            x = input_tensor('x', (size, 7))
            self.compare(Kernel('empty', x + 1), {'x': np.zeros((size, 7), np.float32)}, rows=0)

    def test_reject_unstaged_dependencies(self):
        x, idx = input_tensor('x', (11, 7)), input_tensor('i', (2,), 'i32')
        for output in (x.sum(1).sum(0), x / x.sum(0), (x + 1)[::2],
                       scatter(x.sum(1), idx, 1), (x, x.sum(0))):
            with self.assertRaises(NotImplementedError):
                partition(Kernel('unsupported', output), Schedule(threads=2))
        with self.assertRaises(ValueError):
            partition(Kernel('symbolic', input_tensor('x', ('M', 7)) + 1), Schedule(threads=2))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'native tests require scheduled Linux job')
class NativePartitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        from aks.pool import NativePool
        cls.temp = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=cls.temp.name)
        cls.pool = NativePool(2, compiler=cls.compiler)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.temp.cleanup()

    def run_kernel(self, kernel, inputs, engine, rows=3):
        for backend in ('llvm', 'c'):
            for policy in ('static', 'dynamic', 'caller'):
                executable = self.compiler.build(kernel, backend=backend, pool=self.pool,
                    schedule=Schedule(threads=2, task_rows=rows, task_policy=policy, matrix_engine=engine,
                        tile=(1, self.pool.target.sve_bits // 16, 1) if engine == 'sve' else (16, 32, 32)))
                for prepare in (executable.prepare, executable.prepare_launch):
                    prepared = prepare(**inputs)
                    for actual, expected in zip(prepared(), kernel.interpret(**inputs)):
                        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-5)
                    prepared()
                self.assertEqual(executable.metadata['kind'], 'parallel-task-plan')
                if len(executable.children) > 2:
                    self.assertIs(executable.children[0], executable.children[1])
        return executable, prepared

    def test_pointwise_and_normalization(self):
        x = input_tensor('x', (11, 7))
        values = np.arange(77, dtype=np.float32).reshape(11, 7)[:, ::-1]
        self.run_kernel(Kernel('norm', x / (x.abs().max(1, keepdims=True) + 1)), {'x': values}, 'sve')
        self.run_kernel(Kernel('point', x + x[1, 2]), {'x': values}, 'scalar')

    def test_fp32_and_int8_matmul(self):
        for dtype, np_dtype in (('f32', np.float32), ('i8', np.int8)):
            a, b = input_tensor('a', (35, 9), dtype), input_tensor('b', (9, 17), dtype)
            arrays = {'a': np.arange(315, dtype=np_dtype).reshape(35, 9) % 5,
                      'b': np.arange(153, dtype=np_dtype).reshape(9, 17) % 7}
            self.run_kernel(Kernel('product', a @ b), arrays, 'sme', 16)

    def test_block_scaled_matmul(self):
        a, b = input_tensor('a', (35, 9), 'i8'), input_tensor('b', (9, 17), 'i8')
        sa, sb = input_tensor('sa', (9, 3)), input_tensor('sb', (3, 6))
        arrays = {'a': np.arange(315, dtype=np.int16).astype(np.int8).reshape(35, 9) % 5,
                  'b': np.arange(153, dtype=np.int16).astype(np.int8).reshape(9, 17) % 7,
                  'sa': np.full((9, 3), .25, np.float32), 'sb': np.full((3, 6), .5, np.float32)}
        self.run_kernel(Kernel('scaled', block_scaled_matmul(a, b, sa, sb, block=(4, 3, 4))), arrays, 'sme', 16)

    def test_shape_views_gather_multi_output(self):
        x, i = input_tensor('x', (11, 7)), input_tensor('i', (11, 3), 'i32')
        values = np.arange(77, dtype=np.float32).reshape(11, 7)
        self.run_kernel(Kernel('outputs', (x + 1, x.sum(1, keepdims=True))), {'x': values}, 'sve')
        self.run_kernel(Kernel('reshape', (x + 1).reshape(77, 1)), {'x': values}, 'sve', 7)
        self.run_kernel(Kernel('lookup', gather(x[0], i)),
            {'x': values, 'i': np.arange(33, dtype=np.int32).reshape(11, 3) % 7}, 'sve')

    def test_jit_and_empty(self):
        from aks.runtime import JITKernel
        x = input_tensor('x', ('M', 7))
        kernel = Kernel('jit_parallel', x * 2)
        jit = JITKernel(kernel, compiler=self.compiler, pool=self.pool,
                        schedule=Schedule(threads=2, matrix_engine='sve', tile=(1, self.pool.target.sve_bits // 16, 1)))
        for size in (0, 1, 11, 7, 11):
            values = np.arange(size * 7, dtype=np.float32).reshape(size, 7)
            np.testing.assert_array_equal(jit(x=values)[0], values * 2)
        self.assertEqual(len(jit.specializations), 4)

    def test_buffers_pool_budget_and_lifetime(self):
        from aks.pool import validate_batch
        x = input_tensor('x', (11, 7))
        kernel, values = Kernel('point_inplace', x * 2), np.ones((11, 7), np.float32)
        with self.assertRaises(ValueError): self.compiler.build(kernel, schedule=Schedule(threads=2))
        with self.assertRaises(ValueError):
            self.compiler.build(kernel, pool=self.pool, schedule=Schedule(threads=3))
        exe = self.compiler.build(kernel, pool=self.pool,
            schedule=Schedule(threads=2, matrix_engine='sve', tile=(1, self.pool.target.sve_bits // 16, 1)))
        prepared = exe.prepare(x=values, outputs=[values])
        prepared()
        np.testing.assert_array_equal(values, 2)
        values.fill(3)
        prepared()
        np.testing.assert_array_equal(values, 6)
        with self.assertRaises(TypeError): validate_batch([prepared])
        with self.assertRaises(ValueError): exe.prepare(x=values, outputs=[values[::-1]])
        with self.assertRaises(ValueError): exe.prepare(x=values, workspace=values)
        values.shape = (77,)
        with self.assertRaisesRegex(ValueError, 'metadata changed'): prepared()


if __name__ == '__main__': unittest.main()
