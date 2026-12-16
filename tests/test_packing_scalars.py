"""Packing retention uses private values and restores the lowering scope."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from aks import input_tensor
from aks.packing_scalars import retain


class PackingScalarTests(unittest.TestCase):
    def test_deduplicated_private_integer_snapshot_and_scoped_restore(self):
        private, public, vector = [input_tensor(n, s, 'i32') for n, s in
                                   (('capture_0', ()), ('public', ()), ('state_0', (16,)))]
        floating = input_tensor('capture_1', (), 'f32')
        already = input_tensor('iteration', (), 'i32')
        expression = private + public + vector + floating.cast('i32', rounding='trunc', saturate=True) + already
        read = SimpleNamespace(args=(None, None, expression, expression > 0, None))
        driver = SimpleNamespace(materialized={private: (0, 'i32'), vector: (64, 'i32'),
            floating: (128, 'f32')}, region_values={already: 'outer'},
            const=Mock(return_value=0), materialized_load=Mock(return_value='retained'))
        with retain(driver, read, []):
            self.assertEqual(driver.region_values, {already: 'outer', private: 'retained'})
            with retain(driver, read, []):
                self.assertEqual(driver.materialized_load.call_count, 1)
        self.assertEqual(driver.region_values, {already: 'outer'})
        with self.assertRaisesRegex(RuntimeError, 'probe'):
            with retain(driver, read, []): raise RuntimeError('probe')
        self.assertEqual(driver.region_values, {already: 'outer'})


if __name__ == '__main__': unittest.main()
