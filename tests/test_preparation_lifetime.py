"""Address-free packing placement and exact private workspace budgets."""

from dataclasses import replace
import itertools
import math
import random
import unittest

from aks.preparation_lifetime import (
    _PreparationCall, _PreparationUse, _plan_preparation_lifetimes,
)


def use(size, moving, written):
    return _PreparationUse(size, tuple(moving), tuple(written))


class PreparationLifetimeTests(unittest.TestCase):
    def test_full_call_storage_once_not_sum_of_hoisted_regions(self):
        calls = (
            _PreparationCall((0, 0), (3,), 193, (use(64, [False], [False]), use(32, [False], [False]))),
            _PreparationCall((0, 1), (3,), 65, (use(16, [False], [False]), use(16, [True], [False]))),
        )
        plan = _plan_preparation_lifetimes(calls)
        self.assertEqual([(e.path, e.destinations, e.offset) for e in plan.entries],
                         [((0, 0), (0, 0), 0), ((0, 1), (0, None), 256)])
        self.assertEqual((plan.workspace_bytes, plan.hoisted_regions, plan.saved_preparation_executions),
                         (384, 3, 6))
        # Concurrent regions retain separate storage, even for identical facts.
        self.assertEqual(sum(_plan_preparation_lifetimes(calls).workspace_bytes for _ in range(2)), 768)

    def test_zero_singleton_and_top_level_calls_need_no_storage(self):
        for counts in ((), (0,), (1,), (5, 0, 3), (1, 1)):
            call = _PreparationCall((0,), counts, 64,
                                    (use(64, [False]*len(counts), [False]*len(counts)),))
            plan = _plan_preparation_lifetimes((call,))
            self.assertEqual((plan.entries, plan.workspace_bytes, plan.hoisted_regions,
                              plan.saved_preparation_executions), ((), 0, 0, 0))

    def test_crossing_outer_writer_and_singleton_inner_loop(self):
        call = _PreparationCall((0, 0, 0), (2, 3), 64,
                                (use(64, [False, False], [True, False]),))
        plan = _plan_preparation_lifetimes((call,))
        self.assertEqual(plan.entries[0].destinations, (1,))
        self.assertEqual(plan.saved_preparation_executions, 4)
        self.assertFalse(_plan_preparation_lifetimes((replace(call, trip_counts=(2, 1)),)).entries)
        invariant = replace(call, trip_counts=(2, 1), regions=(use(64, [False]*2, [False]*2),))
        self.assertEqual(_plan_preparation_lifetimes((invariant,)).entries[0].destinations, (0,))

    def test_exhaustive_three_level_effects_against_boundary_oracle(self):
        for counts in itertools.product((0, 1, 3), repeat=3):
            for effects in itertools.product((False, True), repeat=6):
                moving, written = effects[:3], effects[3:]
                for size in (0, 16):
                    call = _PreparationCall((0,), counts, 65, (use(size, moving, written),))
                    plan = _plan_preparation_lifetimes((call,))
                    # Enumerate legal boundaries independently of the planner's
                    # reverse traversal. An outer boundary must cross all inner loops.
                    candidates = [depth for depth in range(3)
                                  if size and all(counts) and math.prod(counts[depth:]) > 1
                                  and not any(moving[depth:]) and not any(written[depth:])]
                    if not candidates:
                        self.assertEqual((plan.entries, plan.workspace_bytes,
                                          plan.saved_preparation_executions), ((), 0, 0))
                    else:
                        depth = min(candidates)
                        self.assertEqual(plan.entries[0].destinations, (depth,))
                        self.assertEqual(plan.workspace_bytes, 128)
                        self.assertEqual(plan.saved_preparation_executions,
                                         math.prod(counts)-math.prod(counts[:depth]))

    def test_multiple_templates_randomized_storage_and_event_counts(self):
        rng = random.Random(403)
        for _ in range(200):
            calls, expected, cursor, saved, hoisted = [], [], 0, 0, 0
            for index in range(rng.randrange(1, 9)):
                counts = tuple(rng.randrange(4) for _ in range(rng.randrange(1, 5)))
                regions = tuple(use(rng.choice((0, 8, 17)),
                                    [rng.choice((True, False)) for _ in counts],
                                    [rng.choice((True, False)) for _ in counts])
                                for _ in range(rng.randrange(4)))
                capacity = sum(r.size for r in regions)+rng.randrange(128)
                calls.append(_PreparationCall((index,), counts, capacity, regions))
                destinations = []
                for region in regions:
                    candidates = [d for d in range(len(counts)) if region.size and all(counts)
                                  and math.prod(counts[d:]) > 1
                                  and not any(region.moving[d:]) and not any(region.written[d:])]
                    depth = min(candidates) if candidates else None
                    destinations.append(depth)
                    if depth is not None:
                        # Count actual dynamic producer events in a tiny loop nest.
                        hoisted += 1
                        saved += len(list(itertools.product(*(range(n) for n in counts))))
                        saved -= len(list(itertools.product(*(range(n) for n in counts[:depth]))))
                if any(d is not None for d in destinations):
                    expected.append(((index,), tuple(destinations), cursor))
                    cursor += (capacity+63)//64*64
            plan = _plan_preparation_lifetimes(calls)
            self.assertEqual([(e.path, e.destinations, e.offset) for e in plan.entries], expected)
            self.assertEqual((plan.workspace_bytes, plan.hoisted_regions, plan.saved_preparation_executions),
                             (cursor, hoisted, saved))

    def test_malformed_facts_fail_closed(self):
        for args in ((-1, (), ()), (True, (), ()), (1, [False], (False,)),
                     (1, (False,), ()), (1, (0,), (False,))):
            with self.assertRaises(ValueError): _PreparationUse(*args)
        valid = _PreparationCall((0,), (3,), 64, (use(64, [False], [False]),))
        for change in (dict(path=()), dict(path=(True,)), dict(trip_counts=(True,)),
                       dict(trip_counts=(-1,)), dict(trip_counts=()), dict(workspace_bytes=63),
                       dict(workspace_bytes=True), dict(regions=list(valid.regions))):
            with self.assertRaises(ValueError): replace(valid, **change)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            _plan_preparation_lifetimes((valid, valid))
        with self.assertRaises(TypeError): _plan_preparation_lifetimes((object(),))


if __name__ == '__main__': unittest.main()
