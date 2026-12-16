"""Policy identities retain alias topology without recording process addresses."""
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, TuningDatabase, input_tensor, tune_cached
from aks.tuning import _context
import test_tuning


class TuningAliasContextTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_tuning.TuningTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def context(self, inputs):
        f = self.fixture
        with patch('aks.tuning._package_identity', return_value={}):
            return _context(f.compiler, f.target, None, f.kernel, inputs, (np.empty(4, 'f4'),), {'test': True})

    def test_aliases_offsets_negative_strides_and_relocation(self):
        first, second = np.empty(40, 'f4'), np.empty(40, 'f4')
        before = dict(a=first[2:10:2], b=first[7:0:-2], c=first[25:29])
        moved = dict(a=second[22:30:2], b=second[27:20:-2], c=second[5:9])
        expected = self.context(before)
        self.assertEqual(expected, self.context(moved))
        self.assertEqual(expected, self.context(dict(reversed(tuple(moved.items())))))
        self.assertNotEqual(expected, self.context(dict(moved, b=second[26:19:-2])))
        self.assertNotEqual(expected, self.context(dict(moved, a=moved['a'].copy())))
        for array in before.values():
            self.assertNotIn(str(array.ctypes.data), str(expected))

    def test_exact_aliases_and_ndarray_subclasses(self):
        class Array(np.ndarray):
            pass
        x = np.ones(8, 'f4')
        aliases = self.context(dict(a=x, b=x.view()))
        self.assertEqual(aliases, self.context(dict(a=x.view(Array), b=x.view(Array))))
        self.assertNotEqual(aliases, self.context(dict(a=x, b=x.copy())))

    def test_database_misses_for_changed_aliases_and_hits_for_relocated_aliases(self):
        from pathlib import Path
        f = self.fixture
        kernel = Kernel('aliased_tuning', input_tensor('x', (8,))+input_tensor('y', (8,)))
        database = TuningDatabase(Path(f.temp.name)/'aliases.sqlite3')

        def build(kernel, *, schedule, **kwargs):
            exe = f.build(kernel, schedule=schedule, **kwargs)
            prepare = exe.prepare
            def bound(**values):
                self.assertEqual(values['x'].shape, values['y'].shape)
                return prepare(**values)
            exe.prepare = bound
            return exe

        f.compiler.build = build
        def select(x, y):
            return tune_cached(kernel, dict(x=x, y=y), f.configs, compiler=f.compiler,
                database=database, reference=(x+y,), rtol=0, atol=0,
                environment={'memory': 'alias-test'}, target=f.target, rounds=2, repetitions=1, warmups=0)

        initial = select(f.x, f.x.view())
        self.assertFalse(initial.reused)
        moved = f.x.copy()
        with patch('aks.tuning_database.tune', side_effect=AssertionError('alias relocation missed cache')):
            hit = select(moved, moved.view())
        self.assertTrue(hit.reused)
        self.assertEqual(initial.cache_key, hit.cache_key)
        independent = select(moved, moved.copy())
        self.assertFalse(independent.reused)
        self.assertNotEqual(initial.cache_key, independent.cache_key)
        self.assertEqual(len(database.history(initial.cache_key)), 1)
        from aks.tuning import _restore_report
        with patch.object(f.compiler, 'build', side_effect=AssertionError('mismatched aliases compiled')):
            with self.assertRaisesRegex(ValueError, 'context mismatch'):
                _restore_report(initial.report, kernel, dict(x=moved, y=moved.copy()), f.configs,
                    compiler=f.compiler, reference=(moved*2,), rtol=0, atol=0,
                    environment={'memory': 'alias-test'}, target=f.target)


if __name__ == '__main__':
    unittest.main()
