"""Lookahead uses physical byte progress and never hints the unguarded tail."""
import random
import unittest

from aks.prefetch_window import bounded_lookahead


class PrefetchWindowTests(unittest.TestCase):
    def test_private_cache_budget_counts_distinct_reduction_inputs(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from aks import input_tensor
        from aks.reduction_prefetch import qualify
        lowerer = SimpleNamespace(target=object())
        for length in (511, 512, 513):
            x = input_tensor('x', (3, length))
            y = input_tensor('y', (3, length))
            with patch('aks.cache_locality.private_l2_bytes', return_value=4096):
                self.assertEqual(qualify(lowerer, (x * y).sum(-1)), length > 512)
                self.assertFalse(qualify(lowerer, (x * x).sum(-1)))
                self.assertFalse(qualify(lowerer, (x * y).sum(0)))
            with patch('aks.cache_locality.private_l2_bytes', return_value=None):
                self.assertFalse(qualify(lowerer, (x * y).sum(-1)))

    def test_physical_width_changes_elements_but_not_requested_bytes(self):
        for size in (1,2,4,8):
            plan = bounded_lookahead(8192,16,size,4096)
            self.assertEqual(plan.ahead_bytes,4096)
            self.assertEqual(plan.ahead_elements,4096//size)
            self.assertEqual(plan.prefix_iterations+plan.ahead_iterations,8192)

    def test_non_power_of_two_stride_and_exact_boundary(self):
        plan = bounded_lookahead(16*22,48,4,4096)
        self.assertEqual(plan.ahead_bytes,4224)
        self.assertIsNone(bounded_lookahead(16*22-1,48,4,4096))
        self.assertLess(plan.last_hint_byte+4,plan.valid_bytes)
        # The prefix's last request targets the last full iteration, never
        # the partial vector or a following logical row.
        self.assertEqual((plan.prefix_iterations-1)*48+plan.ahead_elements,(16*22-1)*48)

    def test_all_hint_addresses_stay_in_full_iteration_interval(self):
        rng = random.Random(114220)
        for _ in range(300):
            extent = rng.randrange(1,10000)
            width = rng.randrange(1,100)
            size = rng.choice((1,2,4,8))
            distance = rng.randrange(1,20000)
            plan = bounded_lookahead(extent,width,size,distance)
            if plan is None: continue
            self.assertGreaterEqual(plan.ahead_bytes,distance)
            self.assertLess(plan.ahead_bytes,distance+width*size)
            for index in (0,plan.prefix_iterations//2,plan.prefix_iterations-1):
                address = (index*width+plan.ahead_elements)*size
                self.assertGreaterEqual(address,0)
                self.assertLessEqual(address+size,plan.valid_bytes)

    def test_empty_overflow_and_invalid_units(self):
        self.assertIsNone(bounded_lookahead(0,16,4,4096))
        self.assertIsNone(bounded_lookahead(1<<62,16,4,4096))
        for args in ((-1,16,4,4096),(100,0,4,4096),(100,16,0,4096),
                     (100,16,4,0),(100,16,4,4.0),(True,16,4,4096)):
            with self.assertRaises(ValueError): bounded_lookahead(*args)


if __name__ == '__main__':
    unittest.main()
