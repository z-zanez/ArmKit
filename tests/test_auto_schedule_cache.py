"""Real discovery/cache integration with a synthetic executor and clock."""

from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, TuningDatabase, input_tensor, tune_auto
from test_auto_schedule import TARGET, offline_compiler
from _synthetic_compiler import SyntheticCompiler
import test_tuning as tuning_tests


class AutoScheduleCacheTests(unittest.TestCase):
    def setUp(self):
        self.fixture = tuning_tests.TuningTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.compiler = SyntheticCompiler.__new__(SyntheticCompiler)
        self.compiler.identity = offline_compiler().identity
        self.compiler.build = self.fixture.build
        self.kernel = Kernel('cached_auto', input_tensor('x', ('N',)) * 2)
        self.path = Path(self.fixture.temp.name) / 'auto.sqlite3'
        self.database = TuningDatabase(self.path)
        host = patch('aks.target.Target.host', return_value=TARGET)
        host.start()
        self.addCleanup(host.stop)

    def run_auto(self, *, inputs=None, **kwargs):
        options = dict(compiler=self.compiler, target=TARGET, database=self.database,
            reference=(self.fixture.x * 2,), rtol=0, atol=0,
            environment={'memory': 'synthetic-executor'}, rounds=4,
            repetitions=2, warmups=1)
        options.update(kwargs)
        return tune_auto(self.kernel, {'x': self.fixture.x} if inputs is None else inputs, **options)

    def test_reopen_hit_validates_new_values_without_timing_search(self):
        first = self.run_auto()
        self.assertFalse(first.reused)
        self.assertEqual(len(first.report['candidates']), 4)
        self.fixture.x += 3
        self.fixture.builds.clear()
        with patch('aks.tuning_database.tune', side_effect=AssertionError('unexpected search')):
            second = self.run_auto(database=TuningDatabase(self.path))
        self.assertTrue(second.reused)
        self.assertEqual(first.cache_key, second.cache_key)
        self.assertEqual(first.cache_digest, second.cache_digest)
        self.assertEqual(first.report, second.report)
        self.assertEqual(self.fixture.builds, [first.configuration.schedule])
        np.testing.assert_array_equal(second.call()[0], self.fixture.x * 2)
        self.assertEqual(len(self.database.history(first.cache_key)), 1)

    def test_environment_and_search_contract_changes_miss(self):
        first = self.run_auto()
        for options in (dict(environment={'memory': 'different'}), dict(rounds=6),
                        dict(rtol=1e-6), dict(workspace_limit=0), dict(backend='c'),
                        dict(policy=None)):
            with self.subTest(options=options):
                other = self.run_auto(**options)
                self.assertFalse(other.reused)
                self.assertNotEqual(first.cache_key, other.cache_key)
        self.assertTrue(self.run_auto().reused)

    def test_toolchain_and_package_identity_changes_miss(self):
        first = self.run_auto()
        self.compiler.identity = {**self.compiler.identity, 'revision': 'changed'}
        other = self.run_auto()
        self.assertFalse(other.reused)
        self.assertNotEqual(first.cache_key, other.cache_key)
        from aks.tuning import _package_identity
        identity = {**_package_identity(), 'synthetic-version-marker': 'f' * 64}
        with patch('aks.tuning._package_identity', return_value=identity):
            changed = self.run_auto()
        self.assertFalse(changed.reused)
        self.assertNotEqual(other.cache_key, changed.cache_key)

    def test_shapes_and_layouts_miss(self):
        first = self.run_auto()
        self.fixture.x = self.fixture.x[::-1]
        layout = self.run_auto()
        self.assertFalse(layout.reused)
        self.assertNotEqual(first.cache_key, layout.cache_key)
        self.fixture.x = np.arange(13, dtype='f4')
        shape = self.run_auto()
        self.assertFalse(shape.reused)
        self.assertNotEqual(layout.cache_key, shape.cache_key)

    def test_explicit_scalar_key_changes_miss(self):
        flag = np.array(1, dtype='f4')
        self.kernel = Kernel('keyed_auto', input_tensor('x', ('N',)) * 2 +
                             input_tensor('flag', ()) * 0)
        inputs = {'x': self.fixture.x, 'flag': flag}
        keyed = self.run_auto(inputs=inputs, key_inputs=('flag',))
        flag[...] = 2
        changed = self.run_auto(inputs=inputs, key_inputs=('flag',))
        self.assertFalse(changed.reused)
        self.assertNotEqual(keyed.cache_key, changed.cache_key)

    def test_hit_preserves_accuracy_checks_and_active_record(self):
        first = self.run_auto()
        self.fixture.wrong = True
        with patch('aks.tuning_database.tune', side_effect=RuntimeError('unexpected search')):
            with self.assertRaises(AssertionError): self.run_auto()
        self.assertEqual(self.database.lookup(first.cache_key).digest, first.cache_digest)

    def test_corrupt_record_is_not_replaced_by_a_new_search(self):
        first = self.run_auto()
        with sqlite3.connect(self.path) as connection:
            connection.execute('UPDATE reports SET report=? WHERE digest=?', ('{}', first.cache_digest))
        self.fixture.builds.clear()
        with patch('aks.tuning_database.tune', side_effect=AssertionError('unexpected search')):
            with self.assertRaisesRegex(ValueError, 'checksum'): self.run_auto()
        self.assertFalse(self.fixture.builds)

    def test_invalid_database_rejected_before_discovery(self):
        with patch.object(self.compiler, 'inspect', side_effect=AssertionError('unexpected discovery')):
            for value in (self.path, False, {}, object()):
                with self.assertRaisesRegex(TypeError, 'TuningDatabase'):
                    self.run_auto(database=value)

    def test_no_database_preserves_uncached_workflow(self):
        with patch('aks.auto_schedule.tune_cached', side_effect=AssertionError('unexpected cache')):
            first = self.run_auto(database=None)
            second = self.run_auto(database=None)
        self.assertFalse(first.reused)
        self.assertFalse(second.reused)
        self.assertFalse(hasattr(second, 'cache_key'))


if __name__ == '__main__': unittest.main()
