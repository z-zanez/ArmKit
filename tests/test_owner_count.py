"""Bounded owner selection agrees with exhaustive feasible ranking."""
import unittest
from types import SimpleNamespace
from aks.grid_partitioned_owner import _select_count, partition
from aks.grid_shared_packing import SharedGridPacking


class OwnerCountTests(unittest.TestCase):
    def test_real_resource_admission_is_a_prefix(self):
        for workers in (2, 4, 16, 32):
            for domains in (1, 3, 7):
                for extent in (17, 65, 129):
                    read = SimpleNamespace(bytes=256, trips=3, grid=(domains, 3), axes=(1,), layout=None)
                    plan = SharedGridPacking((extent, domains), (read,), (), None, 0, 4096, (1,), 768)
                    first = max(2, (workers+domains-1)//domains)
                    limit = min((2*workers+domains-1)//domains, extent//2)
                    for cache in (2048, 8192, 131072):
                        for capacity in (1, 1 << 20):
                            states = [partition(plan, 0, p).selection(workers,
                                private_cache_bytes=cache, workspace_limit=capacity)['selected']
                                for p in range(first, limit+1)]
                            self.assertEqual(states, sorted(states, reverse=True))

    def test_worker_tail_and_resource_boundaries(self):
        for workers in range(1, 33):
            for domains in range(1, 2 * workers):
                for extent in (7, 16, 31, 65, 97, 129):
                    limit = min((2*workers + domains - 1)//domains, extent//2)
                    first = max(2, (workers + domains - 1)//domains)
                    for budget in {first-1, first, (first+limit)//2, limit}:
                        valid = [p for p in range(first, limit+1) if p <= budget]
                        def cost(p):
                            waves = (domains*p + workers - 1)//workers
                            return waves*((extent+p-1)//p), waves, p
                        expected = min(valid, key=cost) if valid else None
                        actual = _select_count(domains, workers, extent, limit, lambda p:p <= budget)
                        self.assertEqual(actual, expected, (domains, workers, extent, budget))

    def test_large_offline_budget_has_bounded_queries(self):
        calls = []
        def admissible(p):
            calls.append(p)
            return p <= 50_000_000
        chosen = _select_count(3, 100_000_000, 1_000_000_000, 66_666_667, admissible)
        self.assertEqual(chosen, 50_000_000)
        self.assertLessEqual(len(calls), 32)


if __name__ == '__main__':
    unittest.main()
