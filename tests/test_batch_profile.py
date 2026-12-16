"""Batch work, packing lifetimes and profile-version isolation."""

from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.calibrated_gemm import _features
from aks.execution_profile import _matrix
from aks.work_profile import _compute_work
from test_auto_schedule import TARGET, offline_compiler
from test_work_profile import count_lowered


def graph(dtype='i8', left=(2, 1), right=(1, 3), m=17, n=33, k=19):
    return Kernel('profile_batch', input_tensor('a', left+(m, k), dtype)
                  @ input_tensor('b', right+(k, n), dtype))


def base(dtype='i8'):
    return Schedule(matrix_engine='sme', bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')


def computation(body):
    operations = {'arm_mopa', 'arm_mopa_i8', 'arm_mopa_f16', 'arm_mopa_bf16',
                  'arm_za_read', 'arm_za_read_i32', 'arm_za_zero', 'arm_store', 'arm_store_i32'}
    def computes(block):
        return any(ins.op in operations or computes(ins.body) for ins in block)
    result = []
    for ins in body:
        if ins.op == 'arm_stream': result.extend(computation(ins.body))
        elif ins.op in ('for', 'if') and not computes(ins.body): continue
        else: result.append(replace(ins, body=computation(ins.body)))
    return result


class BatchProfileTests(unittest.TestCase):
    def profile(self, kernel, schedule, backend='llvm', sources=True):
        compiler = offline_compiler()
        with patch('subprocess.run', side_effect=AssertionError('offline inspection launched a process')):
            result = compiler.inspect_gemm_execution(kernel, schedule=schedule, target=TARGET,
                                                      backend=backend, include_sources=sources)
            estimate = compiler.inspect(kernel, schedule=schedule, target=TARGET, backend=backend)
        self.assertEqual(result['version'], 2)
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertFalse(result['measured'])
        self.assertFalse(result['physical_memory_traffic'])
        self.assertTrue(result['preparation_budget_is_upper_bound'])
        self.assertEqual(result['workspace_bytes'], estimate.workspace_bytes)
        self.assertEqual(result['task_count'], estimate.task_count)
        tasks = [t for g in result['groups'] for t in g['tasks']]
        if sources:
            self.assertEqual({t['source_sha256'] for t in tasks}, set(estimate.source_hashes))
        for name in ('logical_operations', 'preparation_capacity_bytes', 'preparation_executions', 'preparation_byte_budget'):
            wanted = result['matrix'][name] if name == 'logical_operations' else result[name]
            self.assertEqual(sum(t[name] for t in tasks), wanted)
        for task in tasks:
            self.assertEqual(task['preparation_capacity_bytes'], sum(r['capacity_bytes'] for r in task['preparation_regions']))
            self.assertEqual(task['preparation_executions'], sum(r['executions'] for r in task['preparation_regions']))
            self.assertEqual(task['preparation_byte_budget'], sum(r['byte_budget'] for r in task['preparation_regions']))
        return result

    def test_packing_depths_have_independent_capacity_and_work(self):
        # INT8 packs 16 outer lanes and four K elements per group, including tails.
        a_bytes, b_bytes = 32*20, 48*20
        for left, right, counts in (((2, 1), (1, 3), (2, 6)), ((2, 3), (), (6, 1)),
                                    ((), (2, 3), (1, 6))):
            kernel = graph(left=left, right=right)
            result = self.profile(kernel, base())
            regions = result['groups'][0]['tasks'][0]['preparation_regions']
            self.assertEqual({r['capacity_bytes']: r['executions'] for r in regions},
                             {a_bytes: counts[0], b_bytes: counts[1]})
            self.assertEqual(result['preparation_capacity_bytes'], a_bytes+b_bytes)
            self.assertEqual(result['preparation_byte_budget'], a_bytes*counts[0]+b_bytes*counts[1])
            self.assertEqual(result['preparation_executions'], sum(counts))
            self.assertEqual(result['matrix']['batch_shape'], [2, 3])
            self.assertEqual(result['matrix']['batch_count'], 6)
            self.assertEqual(result['matrix']['logical_operations'], 2*6*17*33*19)

    def test_serial_private_shared_types_and_grid_work(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            kernel = graph(dtype, left=(2, 3), right=())
            for backend in ('llvm', 'c'):
                serial = self.profile(kernel, base(dtype), backend)
                for grid in ((1, 0, 0, 0), (0, 0, 16, 32), (1, 0, 16, 0)):
                    schedule = replace(base(dtype), threads=4, task_shape=grid)
                    private = self.profile(kernel, schedule, backend)
                    shared = self.profile(kernel, replace(schedule, shared_packing=True), backend)
                    self.assertEqual(private['matrix'], serial['matrix'])
                    self.assertEqual(shared['matrix'], serial['matrix'])
                    self.assertEqual(private['preparation_capacity_bytes']-shared['preparation_capacity_bytes'],
                                     shared['deduplicated_storage_bytes'])
                    self.assertLessEqual(shared['preparation_byte_budget'], private['preparation_byte_budget'])
                    self.assertTrue(all(r.get('batch_depth', 1) > 0 for t in shared['groups'][1]['tasks']
                                        for r in t['preparation_regions']))
                    self.assertTrue(all(t['logical_operations'] == 0 for t in shared['groups'][0]['tasks']))
        # No operand is invariant across every batch axis: setup stays in consumers.
        schedule = replace(base(), threads=4, task_shape=(0, 0, 16, 0), shared_packing=True)
        result = self.profile(graph(), schedule)
        self.assertEqual(result['groups'][0]['tasks'], [])
        self.assertGreater(sum(t['preparation_byte_budget'] for t in result['groups'][1]['tasks']), 0)

    def test_streamed_panels_and_empty_dimensions(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for axis, extent in (('panel_rows', 16), ('panel_columns', 32)):
                kernel = graph(dtype)
                schedule = replace(base(dtype), **{axis: extent})
                result = self.profile(kernel, schedule)
                regions = result['groups'][0]['tasks'][0]['preparation_regions']
                panel = next(r for r in regions if r['kind'] == 'streamed-panel')
                self.assertEqual(panel['executions'], 12)
                groups = 5 if dtype == 'i8' else 10
                padded, capacity = (32, 16) if axis == 'panel_rows' else (48, 32)
                self.assertEqual(panel['capacity_bytes'], capacity*groups*4)
                self.assertEqual(panel['byte_budget'], 6*padded*groups*4)
                shared = self.profile(kernel, replace(schedule, threads=2, task_shape=(1, 0, 0, 0), shared_packing=True))
                self.assertEqual(shared['matrix'], result['matrix'])
                for empty in (graph(dtype, left=(0, 1)), graph(dtype, m=0), graph(dtype, n=0)):
                    record = self.profile(empty, schedule)
                    self.assertEqual(record['workspace_bytes'], 0)
                    self.assertEqual(record['preparation_byte_budget'], 0)
                    self.assertEqual(record['preparation_executions'], 0)
        zero_k = self.profile(graph(k=0), base())
        self.assertEqual(zero_k['matrix']['logical_operations'], 0)
        self.assertEqual(zero_k['preparation_byte_budget'], 0)

    def test_sme_work_matches_generated_batch_loops(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for left, right, m, n, k in (((2, 1), (1, 3), 17, 33, 7),
                                        ((0, 1), (1, 3), 17, 33, 7),
                                        ((2,), (), 0, 33, 7), ((2,), (), 17, 33, 0)):
                kernel, schedule = graph(dtype, left, right, m, n, k), base(dtype)
                program = lower_sme(kernel, schedule, TARGET)
                counts = count_lowered(computation(program.body))
                expected = _compute_work(kernel, schedule, TARGET)
                self.assertEqual(expected['sme_outer_products'], sum(counts[n] for n in
                    ('arm_mopa', 'arm_mopa_i8', 'arm_mopa_f16', 'arm_mopa_bf16')))
                self.assertEqual(expected['za_row_exports'], counts['arm_za_read']+counts['arm_za_read_i32'])
                self.assertEqual(expected['za_zeroes'], counts['arm_za_zero'])
                self.assertEqual(expected['output_vector_stores'], counts['arm_store']+counts['arm_store_i32'])

    def test_work_assignments_and_shared_consumer_preparation(self):
        compiler = offline_compiler()
        kernel = graph(left=(5,), right=())
        for policy in ('static', 'dynamic', 'caller'):
            schedule = replace(base(), threads=2, task_shape=(2, 0, 0), task_policy=policy)
            for shared in (False, True):
                work = compiler.inspect_gemm_work(kernel, schedule=replace(schedule, shared_packing=shared),
                                                 target=TARGET, include_sources=False)
                self.assertEqual(work['version'], 2)
                for group in work['groups']:
                    for name in ('logical_operations', 'preparation_executions', 'preparation_byte_budget'):
                        self.assertEqual(group['totals'][name], sum(t[name] for t in group['tasks']))
                        self.assertGreaterEqual(group['load']['upper_bound'][name], group['load']['lower_bound'][name])
                compute = work['groups'][-1]
                self.assertEqual([t['batch_count'] for t in compute['tasks']], [2, 2, 1])
                if policy == 'static':
                    self.assertEqual([w['task_indices'] for w in compute['load']['workers']], [[0, 1], [2]])
                    self.assertEqual(compute['load']['lower_bound']['logical_operations'], 4*2*17*33*19)
                if policy == 'caller': self.assertEqual(compute['load']['lower_bound'], compute['totals'])
        vector = compiler.inspect_gemm_work(kernel, schedule=Schedule(matrix_engine='sve', tile=(2, 32, 1)), target=TARGET)
        self.assertEqual(vector['execution']['preparation_byte_budget'], 0)
        self.assertIsNone(vector['groups'][0]['totals']['sme_outer_products'])

    def test_views_cheap_profiles_and_model_version_guard(self):
        compiler = offline_compiler()
        a, b = input_tensor('a', (3, 2, 19, 17)), input_tensor('b', (33, 19))
        kernel = Kernel('views_profile', a.transpose(1, 0, 3, 2)[:, ::-1, :, :] @ b.transpose(1, 0))
        for shared in (False, True):
            schedule = replace(base('f32'), threads=4, task_shape=(1, 0, 16, 0), shared_packing=shared)
            full = self.profile(kernel, schedule)
            with (patch.object(compiler, '_source', side_effect=AssertionError('source')),
                  patch('aks.shared_launch.stage_source', side_effect=AssertionError('stage source')),
                  patch('subprocess.run', side_effect=AssertionError('process'))):
                cheap = compiler.inspect_gemm_execution(kernel, schedule=schedule, target=TARGET, include_sources=False)
            self.assertEqual(cheap.pop('source_identity'), 'omitted')
            self.assertFalse(cheap.pop('emitter_checked'))
            full['unique_sources'] = None
            for group in full['groups']:
                for task in group['tasks']: task['source_sha256'] = None
            self.assertEqual(full, cheap)
            with self.assertRaisesRegex(NotImplementedError, 'rank-two cost calibration'):
                _features(cheap)
        with self.assertRaisesRegex(NotImplementedError, 'one matrix product'):
            _matrix(Kernel('two_products', kernel.outputs[0] @ input_tensor('c', (33, 7))))

    def test_specialized_schedules_and_shared_producer_shards(self):
        from test_sme_batch import schedules
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            kernel = graph(dtype, left=(2, 3), right=())
            for schedule in schedules(dtype):
                for shared in (False, True):
                    for backend in ('llvm', 'c'):
                        result = self.profile(kernel, replace(schedule, threads=2,
                            task_shape=(1, 0, 0, 0), shared_packing=shared), backend)
                        self.assertEqual(result['matrix']['logical_operations'], 2*6*17*33*19)
        # Shards share a buffer; each retains a conservative full-region budget.
        schedule = replace(base('f32'), pack_rhs=True, threads=4, task_shape=(1, 0, 0, 0),
                           shared_packing=True, preparation_splits=2)
        result = self.profile(graph('f32', left=(2, 3), right=()), schedule)
        producers = result['groups'][0]['tasks']
        self.assertTrue(producers)
        self.assertEqual({r['shard'] for t in producers for r in t['preparation_regions']}, {0, 1})
        self.assertTrue(all(r['shards'] == 2 for t in producers for r in t['preparation_regions']))


if __name__ == '__main__': unittest.main()
