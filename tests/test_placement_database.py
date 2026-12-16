"""Placement cache contracts; reference execution and synthetic clocks only."""
import gc
from contextlib import closing
import multiprocessing
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (ConfirmationPolicy, PlacementDatabase, TuningDatabase,
                 TuningConflictError, tune_transfer_cached)
from aks.placement_database import _report_key
from aks.placement_tuning import tune_transfer
import test_placement_tuning as placement_tests


def publish_worker(path, report, pipe):
    try:
        record = PlacementDatabase(path).publish(report)
        pipe.send(('ok', record.digest))
    except BaseException as error:
        pipe.send(('error', repr(error)))
    finally:
        pipe.close()


def crash_worker(path):
    connection = sqlite3.connect(path, isolation_level=None)
    connection.execute('BEGIN IMMEDIATE')
    connection.execute('DELETE FROM policies')
    os._exit(0)


class PlacementDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.f = placement_tests.PlacementTuningTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / 'placements.sqlite3'
        self.db = PlacementDatabase(self.path)
        self.report = self.f.tune().report
        gc.collect()
        self.f.prepare_mock.reset_mock()

    def cached(self, **kwargs):
        f = self.f
        options = dict(database=self.db, runtime=f.async_runtime, memory_pool=f.pool,
            outputs=(f.out,), reference=(f.ref,), workspace=f.scratch, rtol=0, atol=0,
            environment={'buffers': 'test-mocked'}, placements=(f.direct, f.staged),
            rounds=4, repetitions=2, warmups=0)
        options.update(kwargs)
        return tune_transfer_cached(f.exe, {'x': f.x}, **options)

    def alternative(self):
        self.f.costs[self.f.direct] = 50
        return self.f.tune().report

    def test_publish_reopen_and_detached_history(self):
        record = self.db.publish(self.report)
        self.assertEqual(record.key, _report_key(self.report))
        self.assertEqual(PlacementDatabase(self.path).lookup(record.key), record)
        detached = record.report
        detached['selected_index'] = -1
        self.assertEqual(record.report, self.report)
        self.assertEqual(self.db.history(record.key), (record,))

    def test_first_publication_wins_not_cross_run_fastest(self):
        first = self.db.publish(self.report)
        second = self.alternative()
        self.assertNotEqual(second['selected_index'], self.report['selected_index'])
        self.assertEqual(self.db.publish(second), first)
        self.assertEqual(self.db.publish(self.report), first)
        self.assertEqual(len(self.db.history(first.key)), 2)

    def test_miss_then_hit_only_prepares_winner_on_changed_data(self):
        first = self.cached()
        self.assertFalse(first.reused)
        self.f.prepare_mock.reset_mock()
        self.f.x += 3
        self.f.ref = self.f.x * 2
        with (patch('aks.placement_database.tune_transfer', side_effect=AssertionError('search')),
              patch('aks.placement_tuning._clock_ns', side_effect=AssertionError('timing')),
              patch('aks.runtime.Compiler.__init__', side_effect=AssertionError('compile'))):
            second = self.cached()
        self.assertTrue(second.reused)
        self.assertEqual(second.cache_key, first.cache_key)
        self.assertEqual(second.cache_digest, first.cache_digest)
        self.assertEqual(second.report, first.report)
        self.assertEqual(self.f.prepare_mock.call_count, 1)
        np.testing.assert_array_equal(self.f.out, self.f.ref)
        with patch.object(self.f.pool, 'zeros', side_effect=AssertionError('replay allocation')):
            second.submit().wait(3)

    def test_changed_contract_and_search_settings_miss(self):
        self.db.publish(self.report)
        variants = (dict(environment={'buffers': 'new'}), dict(rounds=5),
            dict(repetitions=1), dict(warmups=1), dict(max_candidates=1),
            dict(max_seconds=301), dict(rtol=1e-5), dict(pool_limit=32768),
            dict(placements=(self.f.staged, self.f.direct)),
            dict(policy=ConfirmationPolicy(0, rounds=32)))
        for options in variants:
            with self.subTest(options=options):
                result = self.cached(**options)
                self.assertFalse(result.reused)
                self.assertNotEqual(result.cache_key, _report_key(self.report))
                del result

    def test_equivalent_numeric_options_hit(self):
        self.db.publish(self.report)
        self.assertTrue(self.cached(rtol=0., atol=0., max_seconds=300.).reused)

    def test_invalid_requests_rejected_before_lookup_and_mutation(self):
        self.db.publish(self.report)
        self.f.out.fill(7)
        variants = (dict(rounds=True), dict(rounds=1), dict(max_seconds=0),
            dict(environment={}), dict(reference=()), dict(outputs=(self.f.x,)),
            dict(placements=()), dict(placements=(self.f.direct, self.f.direct)),
            dict(workspace=None), dict(database=self.path), dict(rtol=True))
        with patch.object(self.db, 'lookup', side_effect=AssertionError('lookup too early')):
            for options in variants:
                with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                    self.cached(**options)
        np.testing.assert_array_equal(self.f.out, 7)

    def test_corruption_does_not_trigger_search_or_overwrite(self):
        record = self.db.publish(self.report)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute('UPDATE reports SET report=?', ('{}',))
        with patch('aks.placement_database.tune_transfer', side_effect=AssertionError('search')):
            with self.assertRaisesRegex(ValueError, 'checksum'): self.cached()
        with closing(sqlite3.connect(self.path)) as connection, connection:
            self.assertEqual(connection.execute('SELECT digest, report FROM reports').fetchall(), [(record.digest, '{}')])

    def test_numerical_failure_does_not_trigger_research(self):
        self.db.publish(self.report)
        with patch('aks.placement_database.tune_transfer', side_effect=AssertionError('search')):
            with self.assertRaises(AssertionError): self.cached(reference=(self.f.ref + 1,))
        self.assertEqual(len(self.db.history(_report_key(self.report))), 1)

    def test_current_headroom_enforced_on_hit(self):
        self.db.publish(self.report)
        external = self.f.pool.zeros(61440, np.uint8)
        with patch('aks.placement_database.tune_transfer', side_effect=AssertionError('search')):
            with self.assertRaises(MemoryError): self.cached()
        del external
        gc.collect()
        self.assertTrue(self.cached().reused)

    def test_competing_miss_restores_first_publisher(self):
        competing = self.alternative()
        self.f.costs[self.f.direct] = 200
        def concurrent(*args, **kwargs):
            measured = tune_transfer(*args, **kwargs)
            self.db.publish(competing)
            return measured
        with patch('aks.placement_database.tune_transfer', side_effect=concurrent):
            result = self.cached()
        self.assertTrue(result.reused)
        self.assertEqual(result.placement, self.f.direct)
        self.assertEqual(len(self.db.history(result.cache_key)), 2)
        gc.collect()
        self.assertEqual(self.f.pool.stats['live_bytes'], 0)
        np.testing.assert_array_equal(self.f.out, self.f.ref)

    def test_context_changed_during_search_is_not_published(self):
        def changed(*args, **kwargs):
            result = tune_transfer(*args, **kwargs)
            from aks.tuning import _json
            report = result.report
            report['context']['target'] = {}
            result._report = _json(report)
            return result
        with patch('aks.placement_database.tune_transfer', side_effect=changed):
            with self.assertRaisesRegex(RuntimeError, 'context changed'): self.cached()
        self.assertIsNone(self.db.lookup(_report_key(self.report)))

    def test_invalidation_is_conditional_and_retains_history(self):
        first = self.db.publish(self.report)
        with self.assertRaises(TuningConflictError): self.db.invalidate(first.key, expected_digest='0' * 64)
        self.assertTrue(self.db.invalidate(first.key, expected_digest=first.digest))
        self.assertIsNone(self.db.lookup(first.key))
        self.assertFalse(self.db.invalidate(first.key, expected_digest=first.digest))
        second = self.db.publish(self.alternative())
        self.assertNotEqual(second.digest, first.digest)
        with self.assertRaises(TuningConflictError): self.db.invalidate(first.key, expected_digest=first.digest)
        self.assertEqual(len(self.db.history(first.key)), 2)

    def test_failed_transaction_rolls_back_report_and_policy(self):
        first = self.db.publish(self.report)
        alternative = self.alternative()
        with patch.object(self.db, '_lookup', side_effect=RuntimeError('fault')):
            with self.assertRaises(RuntimeError): self.db.publish(alternative)
        self.assertEqual(self.db.history(first.key), (first,))

    def test_schedule_database_cannot_be_opened_as_placement_or_vice_versa(self):
        with self.assertRaisesRegex(ValueError, 'format/version'): TuningDatabase(self.path)
        path = self.path.with_name('schedules.sqlite3')
        TuningDatabase(path)
        with self.assertRaisesRegex(ValueError, 'format/version'): PlacementDatabase(path)

    def test_malformed_report_never_published(self):
        report = self.report
        report['selected_index'] = 0
        with self.assertRaises(ValueError): self.db.publish(report)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            self.assertEqual(connection.execute('SELECT count(*) FROM reports').fetchone(), (0,))

    def test_missing_file_and_wrong_key_are_errors(self):
        first = self.db.publish(self.report)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute('UPDATE reports SET policy_key=?', ('0' * 64,))
        with self.assertRaisesRegex(ValueError, 'mismatched'): self.db.lookup(first.key)
        self.path.rename(self.path.with_name('retained.sqlite3'))
        with self.assertRaises(sqlite3.OperationalError): self.db.lookup(first.key)
        self.assertFalse(self.path.exists())

    def test_concurrent_processes_keep_both_reports(self):
        context = multiprocessing.get_context('spawn')
        children = []
        for report in (self.report, self.alternative()):
            reader, writer = context.Pipe(duplex=False)
            process = context.Process(target=publish_worker, args=(str(self.path), report, writer))
            process.start()
            writer.close()
            children.append((process, reader))
        answers = []
        for process, reader in children:
            process.join(20)
            self.assertFalse(process.is_alive())
            self.assertEqual(process.exitcode, 0)
            self.assertTrue(reader.poll(1))
            answers.append(reader.recv())
            reader.close()
        self.assertEqual(answers[0], answers[1])
        self.assertEqual(answers[0][0], 'ok')
        self.assertEqual(len(self.db.history(_report_key(self.report))), 2)

    def test_process_crash_rolls_back_active_pointer(self):
        first = self.db.publish(self.report)
        process = multiprocessing.get_context('spawn').Process(target=crash_worker, args=(str(self.path),))
        process.start()
        process.join(20)
        self.assertFalse(process.is_alive())
        self.assertEqual(process.exitcode, 0)
        self.assertEqual(self.db.lookup(first.key), first)


if __name__ == '__main__': unittest.main()
