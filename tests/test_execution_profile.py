from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, Target, block_scaled_matmul, input_tensor
from aks.runtime import Compiler


LX2 = Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', 'sme-f32f32',
             'sme-i8i32', 'sme-f16f32', 'sme-b16f32'), sve_bits=512, sme_bits=512)


class ExecutionProfileTests(unittest.TestCase):
    def setUp(self):
        self.compiler = Compiler.__new__(Compiler)
        self.compiler.identity = {'triple': 'aarch64-linux-gnu', 'version': 'BiSheng LLVM 17.0.6'}

    def kernel(self, dtype='f32', shape=(33, 35, 37), scaled=False):
        m, n, k = shape
        a, b = input_tensor('a', (m, k), dtype), input_tensor('b', (k, n), dtype)
        if scaled:
            sa = input_tensor('sa', ((m+7)//8, (k+15)//16))
            sb = input_tensor('sb', ((k+15)//16, (n+7)//8))
            return Kernel('profile', block_scaled_matmul(a, b, sa, sb, block=(8, 8, 16)))
        return Kernel('profile', a @ b)

    def profile(self, kernel, schedule, backend='llvm'):
        with patch('subprocess.run', side_effect=AssertionError('offline inspection ran a process')):
            result = self.compiler.inspect_gemm_execution(kernel, schedule=schedule, target=LX2, backend=backend)
        self.assertEqual(json.loads(json.dumps(result)), result)
        estimate = self.compiler.inspect(kernel, schedule=schedule, target=LX2, backend=backend)
        self.assertEqual(result['workspace_bytes'], estimate.workspace_bytes)
        self.assertEqual(result['task_count'], estimate.task_count)
        self.assertEqual({t['source_sha256'] for g in result['groups'] for t in g['tasks']},
                         set(estimate.source_hashes))
        self.assertFalse(result['measured'])
        return result

    def test_serial_private_shared_types_backends_and_tails(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            kernel = self.kernel(dtype)
            base = Schedule(matrix_engine='sme', bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
            for backend in ('c', 'llvm'):
                with self.subTest(dtype=dtype, backend=backend):
                    serial = self.profile(kernel, base, backend)
                    private = self.profile(kernel, replace(base, threads=4, task_shape=(16, 16)), backend)
                    shared = self.profile(kernel, replace(base, threads=4, task_shape=(16, 16), shared_packing=True), backend)
                    self.assertEqual(serial['matrix']['logical_operations'], 2*33*35*37)
                    self.assertEqual(private['task_count'], 9)
                    self.assertEqual(shared['worker_stages'], 2)
                    self.assertEqual(private['worker_stages'], 1)
                    self.assertEqual(serial['worker_stages'], 0)
                    self.assertLess(shared['preparation_capacity_bytes'], private['preparation_capacity_bytes'])
                    self.assertEqual(private['preparation_capacity_bytes'] - shared['preparation_capacity_bytes'],
                                     shared['deduplicated_storage_bytes'])

    def test_caller_does_not_claim_parallel_compute(self):
        schedule = Schedule(matrix_engine='sme', threads=4, task_rows=16, task_policy='caller')
        for shared in (False, True):
            result = self.profile(self.kernel(), replace(schedule, shared_packing=shared))
            self.assertEqual(result['workers'], 1)
            self.assertEqual(result['worker_stages'], 0)
            self.assertEqual(result['ideal_matrix_operations_per_worker'], 2*33*35*37)

    def test_local_preparation_moves_capacity_without_losing_work(self):
        from functools import partial
        from aks.shared_launch import lower_shared
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for axis in (0, 1):
                schedule = Schedule(matrix_engine='sme', threads=4, task_rows=16,
                    task_axis=axis, shared_packing=True,
                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                kernel = self.kernel(dtype, scaled=dtype == 'i8')
                with patch('aks.shared_launch.lower_shared', partial(lower_shared, fuse_private=False)):
                    before = self.profile(kernel, schedule)
                with patch('aks.shared_launch.lower_shared', partial(lower_shared, fuse_private=True)):
                    after = self.profile(kernel, schedule)
                for field in ('workspace_bytes', 'preparation_capacity_bytes',
                              'deduplicated_storage_bytes', 'matrix'):
                    self.assertEqual(before[field], after[field])
                self.assertLess(after['task_count'], before['task_count'])
                self.assertEqual(sum(t['preparation_capacity_bytes'] for t in before['groups'][1]['tasks']), 0)
                self.assertGreater(sum(t['preparation_capacity_bytes'] for t in after['groups'][1]['tasks']), 0)

    def test_batch_local_setup_preserves_capacity_and_execution_budget(self):
        from functools import partial
        from aks.shared_launch import lower_shared
        from test_batch_profile import graph
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for left, right, grid in (((), (2, 3), (0, 0, 16, 0)),
                                      ((2, 3), (), (0, 0, 0, 16))):
                kernel = graph(dtype, left=left, right=right)
                schedule = Schedule(matrix_engine='sme', threads=4, task_shape=grid,
                    shared_packing=True, bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                self.assertTrue(lower_shared(kernel, schedule, LX2, fuse_private=True).plan.to_dict()['local_preparations'])
                with patch('aks.shared_launch.lower_shared', partial(lower_shared, fuse_private=False)):
                    before = self.profile(kernel, schedule)
                with patch('aks.shared_launch.lower_shared', partial(lower_shared, fuse_private=True)):
                    after = self.profile(kernel, schedule)
                for field in ('workspace_bytes', 'matrix', 'preparation_capacity_bytes',
                              'preparation_executions', 'preparation_byte_budget'):
                    self.assertEqual(before[field], after[field])
                self.assertLess(after['task_count'], before['task_count'])
                local = [r for t in after['groups'][1]['tasks'] for r in t['preparation_regions']
                         if r['kind'] == 'local-setup']
                self.assertTrue(local)
                self.assertTrue(all(r['executions'] == 1 for r in local))

    def test_scaled_reduction_boundaries_and_empty_work(self):
        schedule = Schedule(matrix_engine='sme', threads=4, task_shape=(16, 16), shared_packing=True)
        for shape in ((33, 35, 37), (0, 35, 37), (33, 35, 0)):
            result = self.profile(self.kernel('i8', shape, scaled=True), schedule)
            self.assertEqual(result['matrix']['shape'], list(shape))
            self.assertEqual(result['matrix']['logical_operations'], 2*shape[0]*shape[1]*shape[2])

    def test_zero_k_shared_packing_preserves_private_output_storage(self):
        kernel = self.kernel('i8', (33, 35, 0), scaled=True)
        schedule = Schedule(matrix_engine='sme', threads=4, task_shape=(16, 16), shared_packing=True)
        result = self.profile(kernel, schedule)
        self.assertEqual(result['preparation_capacity_bytes'], 0)
        self.assertEqual(result['groups'][0]['tasks'], [])
        self.assertGreater(result['workspace_bytes'], 0)

    def test_sve_capacity_is_not_reported_as_traffic(self):
        result = self.profile(self.kernel(), Schedule(matrix_engine='sve', tile=(4, 64, 1)))
        self.assertEqual(result['policy'], 'serial')
        self.assertNotIn('memory_traffic_bytes', result)
        self.assertNotIn('predicted_ns', result)

    def test_rejects_unsupported_and_preserves_toolchain_guards(self):
        for kernel, schedule, error in (
            (Kernel('add', input_tensor('a', (16,)) + 1), Schedule(matrix_engine='sve'), NotImplementedError),
            (self.kernel(), Schedule(), NotImplementedError),
            (self.kernel(), Schedule(matrix_engine='sme', tile=(8, 32, 32)), ValueError)):
            with self.assertRaises(error): self.profile(kernel, schedule)
        with self.assertRaises(TypeError):
            self.compiler.inspect_gemm_execution(self.kernel(), schedule=Schedule(), target=None)
        self.compiler.identity['version'] = 'unverified'
        with self.assertRaises(NotImplementedError): self.profile(self.kernel(), Schedule(matrix_engine='sme'))

    def test_lowering_only_matches_resources_without_emitting_sources(self):
        kernels = [self.kernel(t) for t in ('f32', 'i8', 'f16', 'bf16')]
        kernels += [self.kernel('i8', scaled=True), self.kernel('i8', (33, 35, 0), scaled=True)]
        for kernel in kernels:
            base = Schedule(matrix_engine='sme',
                bf16_mode='sme-standard' if kernel.inputs[0].dtype.value == 'bf16' else 'strict')
            for schedule in (base, replace(base, threads=4, task_shape=(16, 16)),
                             replace(base, threads=4, task_shape=(16, 16), shared_packing=True)):
                for backend in ('c', 'llvm'):
                    with self.subTest(kernel=kernel.digest, schedule=schedule, backend=backend):
                        full = self.compiler.inspect_gemm_execution(kernel, schedule=schedule, target=LX2, backend=backend)
                        with (patch.object(self.compiler, '_source', side_effect=AssertionError('source emission')),
                             patch('aks.shared_launch.stage_source', side_effect=AssertionError('stage emission')),
                             patch('subprocess.run', side_effect=AssertionError('process execution'))):
                            cheap = self.compiler.inspect_gemm_execution(kernel, schedule=schedule,
                                target=LX2, backend=backend, include_sources=False)
                        self.assertEqual(cheap.pop('source_identity'), 'omitted')
                        self.assertFalse(cheap.pop('emitter_checked'))
                        self.assertIsNone(cheap['unique_sources'])
                        full['unique_sources'] = None
                        for group in full['groups']:
                            for task in group['tasks']: task['source_sha256'] = None
                        self.assertEqual(cheap, full)

    def test_lowering_only_preserves_target_and_toolchain_checks(self):
        schedule = Schedule(matrix_engine='sme')
        for target in (None, Target('aarch64-linux-gnu')):
            with self.assertRaises((ValueError, TypeError)):
                self.compiler.inspect_gemm_execution(self.kernel(), schedule=schedule, target=target,
                                                     include_sources=False)
        for identity, error in (({'triple': 'x86_64', 'version': 'BiSheng LLVM 17.0.6'}, ValueError),
                                ({'triple': 'aarch64', 'version': 'unverified'}, NotImplementedError)):
            self.compiler.identity = identity
            with self.assertRaises(error):
                self.compiler.inspect_gemm_execution(self.kernel(), schedule=schedule, target=LX2,
                                                     include_sources=False)

    def test_lowering_only_sve_and_invalid_option(self):
        for shared in (False, True):
            schedule = Schedule(matrix_engine='sve', tile=(4, 64, 1), threads=4,
                                task_rows=16, shared_packing=shared)
            full = self.compiler.inspect_gemm_execution(self.kernel(), schedule=schedule, target=LX2)
            resource = self.compiler.inspect_gemm_execution(self.kernel(), schedule=schedule,
                                                            target=LX2, include_sources=False)
            for field in ('workspace_bytes', 'task_count', 'preparation_capacity_bytes',
                          'deduplicated_storage_bytes', 'ideal_matrix_operations_per_worker'):
                self.assertEqual(full[field], resource[field])
        with self.assertRaises(TypeError):
            self.compiler.inspect_gemm_execution(self.kernel(), schedule=schedule, target=LX2,
                                                 include_sources=0)


if __name__ == '__main__':
    unittest.main()
