"""Entry contracts are explicit and never mixed in saved tuning policies."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import TuningConfig, TuningDatabase, restore_tuning, tune_cached
from aks.tuning import _validate_report
from aks.tuning_database import _report_key
import test_tuning as tuning_tests


class _Artifact:
    def __init__(self, library):
        self.library = library


class TuningEntryTests(unittest.TestCase):
    def setUp(self):
        self.f = tuning_tests.TuningTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.f.configs = tuple(TuningConfig(replace(c.schedule, threads=2), c.backend)
                               for c in self.f.configs)
        self.pool = SimpleNamespace(cpus=(0, 1))
        self.entries = []
        build = self.f.compiler.build

        def parallel(*args, **kwargs):
            exe = build(*args, **kwargs)
            exe.children = (_Artifact(exe.library),)
            def prepare_launch(*, buffer_checks, dispatch, **buffers):
                self.entries.append((buffer_checks, dispatch))
                return exe.prepare(**buffers)
            exe.prepare_launch = prepare_launch
            return exe
        self.f.compiler.build = parallel

    def test_default_keeps_native_checks_and_dispatch(self):
        result = self.f.run_tune(pool=self.pool)
        self.assertEqual(self.entries, [('native', 'native')] * 3)
        self.assertNotIn('parallel_entry', result.report)
        explicit = self.f.run_tune(pool=self.pool, parallel_entry='native')
        self.assertEqual(_report_key(result.report), _report_key(explicit.report))

    def test_python_entry_retains_guards_and_measured_selection(self):
        result = self.f.run_tune(pool=self.pool, parallel_entry='python')
        self.assertEqual(self.entries, [('python', 'ctypes')] * 3)
        self.assertEqual(result.report['parallel_entry'], 'python')
        self.assertEqual(result.report['selected'], 2)
        self.assertEqual(_validate_report(result.report), result.report)

    def test_invalid_entry_rejected_before_build_and_in_report(self):
        for entry in (None, False, 'auto', 'unchecked', [], {}):
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, 'parallel_entry'):
                self.f.run_tune(pool=self.pool, parallel_entry=entry)
        self.assertEqual(self.f.builds, [])
        report = self.f.run_tune(pool=self.pool).report
        report['parallel_entry'] = None
        with self.assertRaisesRegex(ValueError, 'parallel_entry'):
            _validate_report(report)

    def test_explicit_restoration_requires_same_entry(self):
        result = self.f.run_tune(pool=self.pool, parallel_entry='python')
        path = Path(self.f.temp.name) / 'python-entry.json'
        result.save(path)
        self.entries.clear()
        common = dict(compiler=self.f.compiler, reference=(self.f.x * 2,), rtol=0, atol=0,
                      environment={'memory': 'test-stub'}, pool=self.pool, target=self.f.target)
        with self.assertRaisesRegex(ValueError, 'parallel entry mismatch'):
            restore_tuning(path, self.f.kernel, {'x': self.f.x}, self.f.configs, **common)
        self.assertEqual(self.entries, [])
        restored = restore_tuning(path, self.f.kernel, {'x': self.f.x}, self.f.configs,
                                  parallel_entry='python', **common)
        self.assertTrue(restored.reused)
        self.assertEqual(self.entries, [('python', 'ctypes')])

    def test_database_separates_entries_and_cache_hit_preserves_guards(self):
        db = TuningDatabase(Path(self.f.temp.name) / 'entry.sqlite3')
        def cached(entry):
            return tune_cached(self.f.kernel, {'x': self.f.x}, self.f.configs,
                database=db, compiler=self.f.compiler, reference=(self.f.x * 2,), rtol=0, atol=0,
                environment={'memory': 'test-stub'}, pool=self.pool, target=self.f.target,
                rounds=2, repetitions=1, warmups=0, parallel_entry=entry)
        native, python = cached('native'), cached('python')
        self.assertNotEqual(native.cache_key, python.cache_key)
        self.assertEqual(python.cache_key, _report_key(python.report))
        self.entries.clear()
        with patch('aks.tuning_database.tune', side_effect=AssertionError('unexpected search')):
            restored = cached('python')
        self.assertTrue(restored.reused)
        self.assertEqual(self.entries, [('python', 'ctypes')])


if __name__ == '__main__':
    unittest.main()
