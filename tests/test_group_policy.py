"""Group report/reuse contracts; all portable execution uses reference callbacks."""

import copy
from contextlib import closing
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (ConfirmationPolicy, GroupScheduleConfig, GroupTuningDatabase, Kernel, KernelGroup,
                 Schedule, TuningDatabase, TuningConflictError, input_tensor,
                 load_group_tuning_report, restore_group_tuning, tune_group_cached)
from aks.group_policy import report_key, validate_group_report
from aks.tuning import _json
from test_auto_schedule import TARGET
import test_group_tuning


def publish_worker(path, report, pipe):
    try:
        record = GroupTuningDatabase(path).publish(report)
        pipe.send(('ok', record.digest))
    except BaseException as error:
        pipe.send(('error', repr(error)))
    finally: pipe.close()


class GroupPolicyTests(unittest.TestCase):
    def setUp(self):
        self.f = test_group_tuning.GroupTuningTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root/'report.json'
        self.result = self.f.search()
        self.result.save(self.path)
        self.report = self.result.report

    def options(self, **kwargs):
        f = self.f
        options = dict(compiler=f.compiler, pool=f.pool, reference=f.refs, rtol=0, atol=0,
            environment={'memory': 'portable-reference-test-only'}, rounds=4, repetitions=3,
            warmups=1, parallel_entry='python', target=TARGET)
        options.update(kwargs)
        return options

    def restore(self, **kwargs):
        group = kwargs.pop('group', self.f.group)
        inputs = kwargs.pop('inputs', self.f.inputs)
        configs = kwargs.pop('configurations', self.f.configs)
        return restore_group_tuning(self.path, group, inputs, configs, **self.options(**kwargs))

    def cached(self, db, **kwargs):
        group = kwargs.pop('group', self.f.group)
        inputs = kwargs.pop('inputs', self.f.inputs)
        configs = kwargs.pop('configurations', self.f.configs)
        return tune_group_cached(group, inputs, configs, database=db, **self.options(**kwargs))

    def save_changed(self, report):
        envelope = dict(report=report, sha256=hashlib.sha256(_json(report).encode()).hexdigest())
        self.path.write_text(json.dumps(envelope), encoding='utf-8')

    def alternative(self, multiplier=.5):
        result = copy.deepcopy(self.report)
        for row in result['candidates']:
            row['samples_ns'] = [v*multiplier for v in row['samples_ns']]
            row['median_ns'] *= multiplier
            row['p95_ns'] *= multiplier
        return result

    def test_roundtrip_validates_without_compiling_or_loading_recorded_paths(self):
        with patch.object(self.f.compiler, 'build_group', side_effect=AssertionError('compile')):
            with patch('ctypes.CDLL', side_effect=AssertionError('load')):
                self.assertEqual(load_group_tuning_report(self.path), self.report)
        modified = copy.deepcopy(self.report)
        for row in modified['candidates']:
            for binary in row['binaries']: binary['path'] = '/must/not/load/untrusted-library.so'
        self.save_changed(modified)
        result = self.restore()
        self.assertTrue(result.reused)
        np.testing.assert_array_equal(result()[0][0], self.f.x+1)

    def test_rehashed_statistical_and_resource_tampering_is_rejected(self):
        mutations = [
            lambda r: r.update(selected=0),
            lambda r: r['candidates'][1].update(median_ns=1),
            lambda r: r['candidates'][1].update(p95_ns=1),
            lambda r: r['candidates'][1]['samples_ns'].pop(),
            lambda r: r['order'][0].reverse(),
            lambda r: r.update(rounds_completed=True),
            lambda r: r.update(max_candidates=1),
            lambda r: r.update(retained_workspace_bytes=9),
            lambda r: r['candidates'][0]['preflight'].update(workspace_bytes=64),
            lambda r: r['candidates'][0].update(build_attempted=False),
            lambda r: r['state_policy'].update(snapshot_bytes=0),
            lambda r: r['state_policy'].update(references=[1, 7]),
            lambda r: r['state_policy'].update(reset_timed=True),
            lambda r: r['context']['bindings']['views'][0].update(offset=1 << 62),
            lambda r: r['context']['bindings']['views'][0].update(strides=[0]),
            lambda r: r['context']['dependency_plan'].update(stages=[[0], [1]]),
            lambda r: r['context']['pool_cpus'].append(1),
            lambda r: r['context'].update(package={}),
            lambda r: r['native_timer'].update(abi=True),
            lambda r: r.update(release_accepted=True),
        ]
        for mutate in mutations:
            changed = copy.deepcopy(self.report)
            mutate(changed)
            with self.subTest(mutation=mutations.index(mutate)):
                with self.assertRaises(ValueError): validate_group_report(changed)

    def test_checksum_and_confirmation_decision_are_recomputed(self):
        data = json.loads(self.path.read_text('utf-8'))
        data['report']['selected'] = 0
        self.path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'checksum'): load_group_tuning_report(self.path)
        report = self.f.search(policy=ConfirmationPolicy(0, rounds=32)).report
        validate_group_report(report)
        report['confirmation']['summary']['accepted'] = False
        with self.assertRaisesRegex(ValueError, 'confirmation'): validate_group_report(report)

    def test_restore_builds_only_approved_winner_and_preserves_outputs(self):
        outputs = ((np.full_like(self.f.x, 18),), (np.full_like(self.f.x, -18),))
        before = len(self.f.fixture.compiled)
        with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('retiming')):
            result = self.restore(outputs=outputs)
        self.assertTrue(result.reused)
        self.assertTrue(all(backend == 'c' for _, _, backend in self.f.fixture.compiled[before:]))
        np.testing.assert_array_equal(outputs[0][0], 18)
        np.testing.assert_array_equal(outputs[1][0], -18)
        self.f.x[...] += 2
        actual = result()
        np.testing.assert_array_equal(actual[0][0], self.f.x+1)
        np.testing.assert_array_equal(actual[1][0], self.f.x*3)

    def test_restore_rejects_changed_context_or_search_before_compilation(self):
        changes = (dict(environment={'memory': 'other'}), dict(repetitions=4), dict(rounds=8),
                   dict(configurations=self.f.configs[::-1]), dict(objective='checked'),
                   dict(parallel_entry='native'), dict(workspace_limit=512), dict(snapshot_limit=512),
                   dict(policy=ConfirmationPolicy(0, rounds=32)))
        with patch.object(self.f.compiler, 'build_group', side_effect=AssertionError('unsafe build')):
            for changed in changes:
                with self.subTest(changed=changed):
                    with self.assertRaisesRegex(ValueError, 'mismatch'): self.restore(**changed)
            fresh = (dict(x=self.f.x.copy()), dict(x=self.f.x.copy()))
            with self.assertRaisesRegex(ValueError, 'mismatch'): self.restore(inputs=fresh)

    def test_fresh_shared_input_allocation_has_same_key(self):
        fresh = self.f.x.copy()+10
        inputs = (dict(x=fresh), dict(x=fresh))
        refs = ((fresh+1,), (fresh*3,))
        result = self.restore(inputs=inputs, reference=refs)
        np.testing.assert_array_equal(result()[1][0], fresh*3)

    def test_binary_and_current_reference_failures_are_not_ignored(self):
        with patch('aks.group_tuning.file_hash', return_value='b'*64):
            with self.assertRaisesRegex(ValueError, 'binary identity'): self.restore()
        outputs = ((np.full_like(self.f.x, -4),), (np.full_like(self.f.x, -5),))
        with self.assertRaises(AssertionError):
            self.restore(outputs=outputs, reference=((self.f.x+4,), self.f.refs[1]))
        np.testing.assert_array_equal(outputs[0][0], -4)
        np.testing.assert_array_equal(outputs[1][0], -5)

    def test_dependent_inplace_restoration_checks_consecutive_references(self):
        initial = self.f.x.copy()
        y = np.full_like(initial, -7)
        a1 = (initial+1)*3
        a2 = (a1+1)*3
        refs = {1: ((initial+1,), (a1,)), 3: ((a2+1,), ((a2+1)*3,))}
        inputs, outputs = (dict(x=self.f.x), dict(x=y)), ((y,), (self.f.x,))
        result = self.f.search(inputs=inputs, outputs=outputs, reference=refs)
        validate_group_report(result.report)
        self.save_changed(result.report)
        restored = self.restore(inputs=inputs, outputs=outputs, reference=refs)
        np.testing.assert_array_equal(self.f.x, initial)
        np.testing.assert_array_equal(y, -7)
        restored()
        np.testing.assert_array_equal(self.f.x, a1)
        self.f.x[...] = initial
        y.fill(-7)
        wrong = {1: refs[1], 3: refs[1]}
        with self.assertRaises(AssertionError): self.restore(inputs=inputs, outputs=outputs, reference=wrong)
        np.testing.assert_array_equal(self.f.x, initial)
        np.testing.assert_array_equal(y, -7)

    def test_mixed_dtype_alias_origin_alignment_is_metadata_only(self):
        parent = np.zeros(16, 'u1')
        byte_view, float_view = parent[1:5], parent[4:8].view('f4')
        a, b = input_tensor('x', (4,), 'u8'), input_tensor('x', (1,))
        group = KernelGroup('overlap_inputs', (Kernel('bytes', a), Kernel('float', b+1)))
        refs = ((byte_view.copy(),), (float_view+1,))
        result = self.f.search(group=group, inputs=(dict(x=byte_view), dict(x=float_view)), reference=refs)
        validate_group_report(result.report)

    def test_database_miss_hit_and_no_timer_on_hit(self):
        db = GroupTuningDatabase(self.root/'groups.sqlite3')
        first = self.cached(db)
        self.assertFalse(first.reused)
        with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('cache hit retimed')):
            second = self.cached(db)
        self.assertTrue(second.reused)
        self.assertEqual(first.cache_key, second.cache_key)
        self.assertEqual(first.cache_digest, second.cache_digest)
        np.testing.assert_array_equal(second()[0][0], self.f.x+1)
        changed = self.cached(db, environment={'memory': 'different placement'})
        self.assertFalse(changed.reused)
        self.assertNotEqual(changed.cache_key, first.cache_key)

    def test_first_publication_wins_history_and_invalidation(self):
        db = GroupTuningDatabase(self.root/'groups.sqlite3')
        first = db.publish(self.report)
        self.assertEqual(db.publish(self.alternative()), first)
        self.assertEqual(len(db.history(first.key)), 2)
        with self.assertRaises(TuningConflictError): db.invalidate(first.key, expected_digest='c'*64)
        self.assertTrue(db.invalidate(first.key, expected_digest=first.digest))
        self.assertIsNone(db.lookup(first.key))
        self.assertEqual(len(db.history(first.key)), 2)

    def test_concurrent_publication_keeps_one_active_record(self):
        path = self.root/'concurrent.sqlite3'
        db = GroupTuningDatabase(path)
        context = multiprocessing.get_context('spawn')
        children = []
        for report in (self.report, self.alternative()):
            parent, child = context.Pipe(duplex=False)
            process = context.Process(target=publish_worker, args=(str(path), report, child))
            process.start()
            child.close()
            children.append((process, parent))
        replies = []
        for process, pipe in children:
            try:
                self.assertTrue(pipe.poll(20))
                replies.append(pipe.recv())
                process.join(20)
                self.assertEqual(process.exitcode, 0)
            finally:
                pipe.close()
                if process.is_alive(): process.terminate(); process.join(10)
        self.assertTrue(all(reply[0] == 'ok' for reply in replies), replies)
        self.assertEqual(replies[0], replies[1])
        self.assertEqual(len(db.history(report_key(self.report))), 2)

    def test_cache_revalidates_concurrent_winner_not_its_own_search(self):
        db = GroupTuningDatabase(self.root/'race.sqlite3')
        original = db.publish
        competitor = self.alternative()
        def publish(report):
            original(competitor)
            return original(report)
        with patch.object(db, 'publish', side_effect=publish): result = self.cached(db)
        self.assertTrue(result.reused)
        self.assertEqual(result.report, competitor)
        self.assertEqual(len(db.history(result.cache_key)), 2)

    def test_corruption_and_current_wrong_results_are_not_cache_misses(self):
        path = self.root/'corrupt.sqlite3'
        db = GroupTuningDatabase(path)
        first = self.cached(db)
        with patch('aks.group_database._tune_group_request', side_effect=AssertionError('unexpected search')) as search:
            with self.assertRaises(AssertionError):
                self.cached(db, reference=((self.f.x+77,), self.f.refs[1]))
            search.assert_not_called()
            with closing(sqlite3.connect(path)) as connection:
                with connection:
                    connection.execute("UPDATE reports SET report='{}' WHERE digest=?", (first.cache_digest,))
            with self.assertRaisesRegex(ValueError, 'checksum'): self.cached(db)
            search.assert_not_called()

    def test_empty_group_and_budget_skips_have_valid_persistent_contracts(self):
        empty = self.f.search(group=KernelGroup('empty', ()), inputs=(), reference=(),
            configurations=(GroupScheduleConfig((), 'llvm', 'static'),))
        validate_group_report(empty.report)
        self.save_changed(empty.report)
        restored = self.restore(group=KernelGroup('empty', ()), inputs=(), reference=(),
            configurations=(GroupScheduleConfig((), 'llvm', 'static'),))
        self.assertEqual(restored(), ())
        limited = self.f.search(max_candidates=1)
        validate_group_report(limited.report)
        self.assertEqual(limited.report['candidates'][1]['status'], 'budget-skipped')
        same = self.f.search(max_candidates=1, policy=ConfirmationPolicy(0, rounds=32))
        validate_group_report(same.report)
        self.assertEqual(same.report['confirmation']['status'], 'same-as-reference')

    def test_caller_scratch_restores_without_expanding_capacity(self):
        scratch = np.empty(128, 'u1')
        db = GroupTuningDatabase(self.root/'workspace.sqlite3')
        first = self.cached(db, workspace=scratch, workspace_limit=128)
        second = self.cached(db, workspace=scratch, workspace_limit=128)
        self.assertTrue(second.reused)
        self.assertEqual(second.report['retained_workspace_bytes'], 128)
        self.assertTrue(any(a is scratch for a in second.prepared._buffers))
        self.save_changed(first.report)
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            self.restore(workspace=np.empty(64, 'u1'), workspace_limit=128)

    def test_integer_and_checked_reports_and_context_are_verified(self):
        x = input_tensor('x', (7,), 'i32')
        data = np.arange(7, dtype='i4')
        group = KernelGroup('integer', (Kernel('twice', x+x),))
        configs = (GroupScheduleConfig((Schedule(),), 'c', 'static'),)
        result = self.f.search(group=group, inputs=(dict(x=data),), reference=((data*2,),),
            configurations=configs, objective='checked')
        validate_group_report(result.report)
        self.save_changed(result.report)
        self.assertEqual(load_group_tuning_report(self.path, context=result.report['context']), result.report)
        with self.assertRaisesRegex(ValueError, 'context mismatch'):
            load_group_tuning_report(self.path, context=self.report['context'])
        restored = self.restore(group=group, inputs=(dict(x=data),), reference=((data*2,),),
            configurations=configs, objective='checked')
        np.testing.assert_array_equal(restored()[0][0], data*2)

    def test_group_and_single_kernel_databases_are_not_interchangeable(self):
        path = self.root/'single.sqlite3'
        other = TuningDatabase(path)
        with self.assertRaises(TypeError): self.cached(other)
        with self.assertRaisesRegex(ValueError, 'format'): GroupTuningDatabase(path)
        with GroupTuningDatabase(self.root/'groups.sqlite3')._connection() as connection:
            self.assertFalse(connection.in_transaction)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled group policy validation required')
class NativeGroupPolicyTests(unittest.TestCase):
    def test_native_cache_restore_and_compilation_disabled_aot(self):
        from aks import CpuTopology, ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from test_group import native_fixture
        from test_sme_batch import reference
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'group-policy'
            compiler = Compiler(cache_dir=root/'kernels')
            group, arrays, schedules = native_fixture()
            refs = tuple((reference(**values),) for values in arrays)
            outputs = tuple((np.zeros(k.outputs[0].shape, k.outputs[0].dtype.numpy_name),) for k in group.kernels)
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    configs = tuple(GroupScheduleConfig(schedules, backend, p) for p in ('static', 'ready'))
                    db = GroupTuningDatabase(root/f'{backend}.sqlite3')
                    options = dict(compiler=compiler, pool=pool, outputs=outputs, reference=refs,
                        rtol=3e-4, atol=3e-4, rounds=4, repetitions=3,
                        environment={'memory': 'default allocator; scheduled correctness, not performance acceptance'})
                    first = tune_group_cached(group, arrays, configs, database=db, **options)
                    self.assertFalse(first.reused)
                    path = root/f'{backend}.json'
                    first.save(path)
                    load_group_tuning_report(path)
                    with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('unexpected retiming')):
                        second = tune_group_cached(group, arrays, configs, database=db, **options)
                        restored = restore_group_tuning(path, group, arrays, configs, **options)
                    self.assertTrue(second.reused)
                    self.assertTrue(restored.reused)
                    bindings = {f'g{i}_{n}': a for i, row in enumerate(arrays) for n, a in row.items()}
                    bindings.update({f'out{i}': out[0] for i, out in enumerate(outputs)})
                    directory = export_program(restored.prepared, root/f'{backend}-program', bindings=bindings)
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT compilation')):
                        with ProgramBundle(directory).prepare(bindings, pool=pool) as program:
                            program()
                            for out, ref in zip(outputs, refs):
                                np.testing.assert_allclose(out[0], ref[0], rtol=3e-4, atol=3e-4)


if __name__ == '__main__': unittest.main()
