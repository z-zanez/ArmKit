import copy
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

from aks import (Kernel, Schedule, TuningConfig, TuningConflictError, TuningDatabase,
                 input_tensor, tune_cached)
from aks.tuning import _json
from aks.tuning_database import _report_key
import test_tuning as tuning_tests


def publish_worker(path, report, connection):
    try:
        record = TuningDatabase(path).publish(report)
        connection.send(('ok', record.digest))
    except BaseException as error:
        connection.send(('error', repr(error)))
    finally:
        connection.close()


def crash_worker(path):
    connection = sqlite3.connect(path, isolation_level=None)
    connection.execute('BEGIN IMMEDIATE')
    connection.execute('DELETE FROM policies')
    os._exit(0)


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.fixture = tuning_tests.TuningTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.report = self.fixture.run_tune().report
        self.path = Path(self.fixture.temp.name) / 'policies.sqlite3'
        self.db = TuningDatabase(self.path)
        self.fixture.builds.clear()
        self.fixture.calls.clear()

    def cached(self, **kwargs):
        f = self.fixture
        options = dict(database=self.db, compiler=f.compiler, reference=(f.x * 2,),
            rtol=0, atol=0, environment={'memory': 'test-stub'}, target=f.target,
            rounds=6, repetitions=3, warmups=1)
        options.update(kwargs)
        return tune_cached(f.kernel, {'x': f.x}, f.configs, **options)

    def alternative(self, multiplier=2):
        report = copy.deepcopy(self.report)
        for row in report['candidates']:
            row['samples_ns'] = [v * multiplier for v in row['samples_ns']]
            row['median_ns'] *= multiplier
            row['p95_ns'] *= multiplier
        return report

    def test_publish_reopen_and_detached_report(self):
        record = self.db.publish(self.report)
        self.assertEqual(record.key, _report_key(self.report))
        self.assertEqual(record.digest, hashlib.sha256(_json(self.report).encode()).hexdigest())
        self.assertEqual(TuningDatabase(self.path).lookup(record.key), record)
        detached = record.report
        detached['selected'] = 0
        self.assertEqual(record.report, self.report)
        self.assertEqual(self.db.history(record.key), (record,))

    def test_first_publication_wins_and_all_measurements_are_retained(self):
        first = self.db.publish(self.report)
        second_report = self.alternative(.5)
        self.assertEqual(self.db.publish(second_report), first)
        self.assertEqual(self.db.publish(self.report), first)
        self.assertEqual(len(self.db.history(first.key)), 2)

    def test_invalidation_uses_compare_and_swap_and_keeps_history(self):
        first = self.db.publish(self.report)
        with self.assertRaises(TuningConflictError):
            self.db.invalidate(first.key, expected_digest='0' * 64)
        self.assertTrue(self.db.invalidate(first.key, expected_digest=first.digest))
        self.assertIsNone(self.db.lookup(first.key))
        self.assertFalse(self.db.invalidate(first.key, expected_digest=first.digest))
        second = self.db.publish(self.alternative())
        self.assertNotEqual(first.digest, second.digest)
        with self.assertRaises(TuningConflictError):
            self.db.invalidate(first.key, expected_digest=first.digest)
        self.assertEqual(len(self.db.history(first.key)), 2)

    def test_cache_miss_then_hit_builds_only_winner(self):
        first = self.cached()
        self.assertFalse(first.reused)
        self.assertEqual(len(self.fixture.builds), 3)
        self.fixture.builds.clear()
        self.fixture.x[:] += 3
        with patch('aks.tuning_database.tune', side_effect=AssertionError('unexpected search')):
            second = self.cached()
        self.assertTrue(second.reused)
        self.assertEqual(first.cache_key, second.cache_key)
        self.assertEqual(first.cache_digest, second.cache_digest)
        self.assertEqual(self.fixture.builds, [first.configuration.schedule])
        np.testing.assert_array_equal(second.call()[0], self.fixture.x * 2)

    def test_changed_environment_budget_accuracy_and_candidate_order_miss(self):
        first = self.cached()
        for options in ({'environment': {'memory': 'different'}}, {'rounds': 8},
                        {'repetitions': 4}, {'max_candidates': 2}, {'rtol': 1e-6}):
            self.fixture.builds.clear()
            other = self.cached(**options)
            self.assertFalse(other.reused)
            self.assertNotEqual(other.cache_key, first.cache_key)
            self.assertTrue(self.fixture.builds)
        self.fixture.configs = self.fixture.configs[::-1]
        self.assertNotEqual(self.cached().cache_key, first.cache_key)

    def test_numerically_equivalent_option_types_match(self):
        first = self.cached()
        other = self.cached(rtol=0., atol=0., max_seconds=300.)
        self.assertEqual(first.cache_key, other.cache_key)
        self.assertTrue(other.reused)

    def test_competing_miss_revalidates_first_committed_choice(self):
        from aks.tuning import tune
        competing = copy.deepcopy(self.report)
        competing['candidates'][0].update(samples_ns=[100.] * 6, median_ns=100., p95_ns=100.)
        competing['selected'] = 0
        def concurrent_publish(*args, **kwargs):
            measured = tune(*args, **kwargs)
            self.db.publish(competing)
            return measured
        with patch('aks.tuning_database.tune', side_effect=concurrent_publish):
            result = self.cached()
        self.assertTrue(result.reused)
        self.assertEqual(result.configuration, self.fixture.configs[0])
        self.assertEqual(len(self.db.history(result.cache_key)), 2)
        np.testing.assert_array_equal(result.call()[0], self.fixture.x * 2)

    def test_cache_hit_keeps_numerical_and_buffer_checks(self):
        first = self.cached()
        self.fixture.wrong = True
        with self.assertRaises(AssertionError): self.cached()
        self.assertIsNotNone(self.db.lookup(first.cache_key))
        self.fixture.builds.clear()
        with self.assertRaises(ValueError): self.cached(outputs=(self.fixture.x,))
        self.assertFalse(self.fixture.builds)

    def test_invalid_options_do_not_become_cache_hits(self):
        self.cached()
        self.fixture.builds.clear()
        for options in ({'rounds': 1}, {'max_seconds': 0}, {'rtol': True},
                        {'database': self.path}, {'reference': (np.zeros(7),)}):
            with self.assertRaises((ValueError, TypeError)): self.cached(**options)
        self.assertFalse(self.fixture.builds)

    def test_corruption_raises_without_researching_or_overwriting(self):
        record = self.db.publish(self.report)
        with sqlite3.connect(self.path) as connection:
            connection.execute('UPDATE reports SET report=? WHERE digest=?', ('{}', record.digest))
        with patch('aks.tuning_database.tune', side_effect=AssertionError('unexpected search')):
            with self.assertRaisesRegex(ValueError, 'checksum'): self.cached()
        self.assertFalse(self.fixture.builds)

    def test_policy_key_and_dangling_record_are_checked(self):
        record = self.db.publish(self.report)
        with sqlite3.connect(self.path) as connection:
            connection.execute('UPDATE reports SET policy_key=?', ('0' * 64,))
        with self.assertRaisesRegex(ValueError, 'mismatched'): self.db.lookup(record.key)
        with sqlite3.connect(self.path) as connection:
            connection.execute('DELETE FROM reports')
        with self.assertRaisesRegex(ValueError, 'dangling'): self.db.lookup(record.key)

    def test_foreign_database_and_version_are_not_reinitialized(self):
        foreign = self.path.with_name('foreign.sqlite3')
        with sqlite3.connect(foreign) as connection:
            connection.execute('CREATE TABLE user_data (value INTEGER)')
            connection.execute('INSERT INTO user_data VALUES (9)')
        with self.assertRaisesRegex(ValueError, 'not an AKS'): TuningDatabase(foreign)
        with sqlite3.connect(foreign) as connection:
            self.assertEqual(connection.execute('SELECT * FROM user_data').fetchall(), [(9,)])
        with sqlite3.connect(self.path) as connection:
            connection.execute('UPDATE metadata SET version=99')
        with self.assertRaisesRegex(ValueError, 'version'): TuningDatabase(self.path)

    def test_missing_database_is_not_silently_recreated(self):
        moved = self.path.with_name('retained.sqlite3')
        self.path.rename(moved)
        with self.assertRaises(sqlite3.OperationalError): self.db.lookup('0' * 64)
        self.assertFalse(self.path.exists())

    def test_validation_and_failed_publication_leave_policy_unchanged(self):
        first = self.db.publish(self.report)
        bad = self.alternative()
        bad['selected'] = 0
        with self.assertRaises(ValueError): self.db.publish(bad)
        with patch.object(self.db, '_lookup', side_effect=RuntimeError('injected transaction failure')):
            with self.assertRaises(RuntimeError): self.db.publish(self.alternative())
        self.assertEqual(self.db.history(first.key), (first,))
        self.assertEqual(self.db.lookup(first.key), first)

    def test_concurrent_process_publication_retains_all_reports(self):
        context = multiprocessing.get_context('spawn')
        channels = [context.Pipe(duplex=False) for _ in range(4)]
        path = self.path.with_name('concurrent-new.sqlite3')
        processes = [context.Process(target=publish_worker,
            args=(str(path), self.alternative(i + 1), channels[i][1])) for i in range(4)]
        messages = []
        try:
            for process, (_, sender) in zip(processes, channels):
                process.start()
                sender.close()
            for receiver, _ in channels:
                self.assertTrue(receiver.poll(30), 'publication worker did not respond')
                messages.append(receiver.recv())
            for process in processes:
                process.join(30)
                self.assertEqual(process.exitcode, 0)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join(5)
            for receiver, sender in channels:
                receiver.close()
                sender.close()
        self.assertEqual({status for status, _ in messages}, {'ok'})
        self.assertEqual(len({digest for _, digest in messages}), 1)
        key = _report_key(self.report)
        database = TuningDatabase(path)
        self.assertEqual(len(database.history(key)), 4)
        self.assertEqual(database.lookup(key).digest, messages[0][1])

    def test_process_crash_rolls_back_uncommitted_policy_change(self):
        record = self.db.publish(self.report)
        process = multiprocessing.get_context('spawn').Process(target=crash_worker, args=(str(self.path),))
        process.start()
        process.join(30)
        self.assertEqual(process.exitcode, 0)
        self.assertEqual(self.db.lookup(record.key), record)
        self.assertEqual(self.db.history(record.key), (record,))

    def test_invalid_identifiers_and_timeout(self):
        for value in ('../bad', '', 'X' * 64, None):
            with self.assertRaises(ValueError): self.db.lookup(value)
        for timeout in (0, -1, True, float('nan')):
            with self.assertRaises(ValueError): TuningDatabase(self.path, timeout=timeout)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeDatabaseTests(unittest.TestCase):
    def test_generic_strided_multioutput_integer_and_empty_cache_hits(self):
        from aks import Target
        from aks.runtime import Compiler
        compiler, target = Compiler(), Target.host()
        with tempfile.TemporaryDirectory() as directory:
            database = TuningDatabase(Path(directory) / 'generic.sqlite3')
            for backend in ('llvm', 'c'):
                configs = tuple(TuningConfig(Schedule(matrix_engine='sve',
                    tile=(1, target.sve_bits // 32 * vectors, 1)), backend) for vectors in (2, 4))
                for dtype in ('f32', 'i32'):
                    for rows in (0, 3):
                        base = np.arange(rows * 17, dtype='f4' if dtype == 'f32' else 'i4').reshape(rows, 17)
                        array = base[:, ::-1]
                        x = input_tensor('x', array.shape, dtype)
                        kernel = Kernel('generic_cached', (x * 2, x + 3))
                        options = dict(database=database, compiler=compiler, target=target,
                            rtol=0, atol=0, environment={'memory': 'caller-default-first-touch'},
                            rounds=4, repetitions=2)
                        first = tune_cached(kernel, {'x': array}, configs,
                            reference=(array * 2, array + 3), **options)
                        self.assertFalse(first.reused)
                        array[:] += 7
                        with patch('aks.tuning_database.tune', side_effect=AssertionError('unexpected search')):
                            second = tune_cached(kernel, {'x': array}, configs,
                                reference=(array * 2, array + 3), **options)
                        self.assertTrue(second.reused)
                        outputs = second.call()
                        np.testing.assert_array_equal(outputs[0], array * 2)
                        np.testing.assert_array_equal(outputs[1], array + 3)

    def test_both_backends_serial_parallel_hit_and_pool_lifetime(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        with tempfile.TemporaryDirectory() as directory:
            database = TuningDatabase(Path(directory) / 'native.sqlite3')
            cpus = CpuTopology.host().select(2, policy='compact')
            with NativePool(2, cpus=cpus, compiler=compiler) as pool:
                a, b = np.ones((17, 13), 'f4'), np.ones((13, 19), 'f4')
                kernel = Kernel('cached_gemm', input_tensor('a', a.shape) @ input_tensor('b', b.shape))
                for backend in ('llvm', 'c'):
                    for threads in (1, 2):
                        configs = (TuningConfig(Schedule(matrix_engine='sme', threads=threads), backend),)
                        options = dict(database=database, compiler=compiler, pool=pool, target=pool.target,
                            rtol=1e-5, atol=1e-4, environment={'memory': 'caller-default-first-touch'},
                            rounds=2)
                        first = tune_cached(kernel, {'a': a, 'b': b}, configs,
                            reference=(a.astype('f8') @ b.astype('f8'),), **options)
                        self.assertFalse(first.reused)
                        a[:] += .125
                        reference = a.astype('f8') @ b.astype('f8')
                        with patch('aks.tuning_database.tune', side_effect=AssertionError('unexpected search')), \
                             patch('subprocess.run', side_effect=AssertionError('unexpected compilation')):
                            second = tune_cached(kernel, {'a': a, 'b': b}, configs,
                                reference=(reference,), **options)
                        self.assertTrue(second.reused)
                        np.testing.assert_allclose(second.call()[0], reference, rtol=1e-5, atol=1e-4)
                        self.assertEqual(len(database.history(second.cache_key)), 1)
            with self.assertRaisesRegex(RuntimeError, 'closed'): second.call()


if __name__ == '__main__': unittest.main()
