"""Real reference execution and mocked OS placement; synthetic timing only."""
import gc
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import (ConfirmationPolicy, NumaAllocator, NumaBufferPool, TransferPlacement,
                 TransferTuningError, transfer_candidates, tune_transfer)
import test_transfer as transfer_tests


class PlacementTuningTests(unittest.TestCase):
    runtime = transfer_tests.TransferTests.runtime
    blocker = transfer_tests.TransferTests.blocker

    def setUp(self):
        transfer_tests.TransferTests.setUp(self)
        self.exe = transfer_tests.TransferTests.executable(self)
        # This is a Python reference stub, not an Arm binary or performance result.
        self.exe.library = Path(__file__)
        self.exe.metadata = {'test_only': 'reference-execution'}
        self.x = np.arange(8, dtype=np.float32)
        self.out = np.empty_like(self.x)
        self.ref = self.x * 2
        self.async_runtime = self.runtime()
        self.scratch = np.empty(0, np.uint8)
        self.direct = TransferPlacement((), (), 'caller')
        self.staged = TransferPlacement(('x',), (0,), 'pool')
        self.duration = 100
        self.ticks = 0
        self.start_tick = True
        self.prepared = []
        self.costs = {self.direct: 200, self.staged: 100}
        original = self.exe.prepare_transfer
        def prepare(*args, **kwargs):
            plan = original(*args, **kwargs)
            self.duration = self.costs.get(plan.placement, 300)
            self.prepared.append(plan.placement)
            return plan
        self.prepare_patch = patch.object(self.exe, 'prepare_transfer', side_effect=prepare)
        self.prepare_mock = self.prepare_patch.start()
        self.addCleanup(self.prepare_patch.stop)
        def clock():
            if not self.start_tick: self.ticks += self.duration
            self.start_tick = not self.start_tick
            return self.ticks
        timer = patch('aks.placement_tuning._clock_ns', side_effect=clock)
        timer.start()
        self.addCleanup(timer.stop)

    def tune(self, **kw):
        args = dict(runtime=self.async_runtime, memory_pool=self.pool, outputs=(self.out,),
                    reference=(self.ref,), rtol=0, atol=0, environment={'buffers': 'test-mocked'},
                    placements=(self.direct, self.staged), workspace=self.scratch,
                    rounds=4, repetitions=2, warmups=0)
        args.update(kw)
        return tune_transfer(self.exe, {'x': self.x}, **args)

    def test_selects_reusable_plan_without_compiling_or_stale_inputs(self):
        with patch('aks.runtime.Compiler.build', side_effect=AssertionError('no compilation')):
            result = self.tune()
        self.assertEqual(result.placement, self.staged)
        self.assertEqual(result.report['selected_index'], 1)
        self.assertEqual([r['median_ns'] for r in result.report['candidates']], [200, 100])
        self.assertEqual(result.report['retained_pool_bytes'], 8192)
        with patch.object(self.pool, 'zeros', side_effect=AssertionError('no replay allocation')):
            self.x += 5
            result.submit().wait(3)
        np.testing.assert_array_equal(self.out, self.x * 2)
        report = result.report
        report['selected_index'] = -1
        self.assertEqual(result.report['selected_index'], 1)
        self.assertEqual(result.report['candidates'][1]['copy_bytes'], self.x.nbytes + self.out.nbytes)

    def test_direct_can_win_and_one_slot_skips_staged_plan(self):
        self.costs[self.direct] = 50
        result = self.tune(runtime=self.runtime(max_pending=1))
        self.assertEqual(result.placement, self.direct)
        self.assertEqual(result.report['candidates'][1]['status'], 'capacity-skipped')
        self.assertEqual(result.report['retained_pool_bytes'], 0)

    def test_page_budget_and_external_leases(self):
        self.pool = NumaBufferPool(NumaAllocator(7, budget_bytes=8192))
        self.addCleanup(self.pool.close)
        external = self.pool.zeros(1)
        result = self.tune()
        self.assertEqual(result.report['candidates'][1]['status'], 'memory-skipped')
        self.assertEqual(result.placement, self.direct)
        del external, result
        gc.collect()
        result = self.tune()
        self.assertEqual(result.placement, self.staged)
        self.assertEqual(self.pool.stats['live_bytes'], 8192)

    def test_sequential_candidates_do_not_sum_capacity(self):
        self.exe.workspace_bytes = 4
        self.pool = NumaBufferPool(NumaAllocator(7, budget_bytes=8192))
        self.addCleanup(self.pool.close)
        p = (TransferPlacement(('x',), ()), TransferPlacement((), (0,)))
        result = self.tune(placements=p, workspace=None)
        self.assertEqual([r['pool_bytes'] for r in result.report['candidates']], [8192, 8192])
        self.assertEqual([r['status'] for r in result.report['candidates']], ['measured', 'measured'])
        self.assertEqual(self.pool.stats['live_bytes'], 8192)
        del result
        gc.collect()
        self.assertEqual(self.pool.stats['live_bytes'], 0)

    def test_zero_pool_limit_keeps_direct(self):
        result = self.tune(pool_limit=0)
        self.assertEqual(result.placement, self.direct)
        self.assertEqual(result.report['candidates'][1]['status'], 'memory-skipped')

    def test_candidates_are_bounded_resolved_and_deduplicated(self):
        candidates = transfer_candidates(self.exe, caller_workspace=True)
        self.assertEqual(len(candidates), 8)
        self.assertEqual(candidates[0], self.direct)
        self.assertEqual(len(set(candidates)), len(candidates))
        result = self.tune(placements=None)
        self.assertEqual(len(result.report['candidates']), 8)
        self.assertEqual(len(transfer_candidates(self.exe)), 4)

    def test_balanced_round_order(self):
        self.tune(rounds=4)
        self.assertEqual(self.prepared[2:-1],
                         [self.direct, self.staged, self.staged, self.direct,
                          self.staged, self.direct, self.direct, self.staged])

    def test_confirmation_keeps_small_gain_reference_and_accepts_large_gain(self):
        self.costs[self.staged] = 198
        policy = ConfirmationPolicy(0, rounds=32)
        result = self.tune(policy=policy)
        self.assertEqual(result.placement, self.direct)
        self.assertFalse(result.report['confirmation']['summary']['accepted'])
        self.costs[self.staged] = 100
        result = self.tune(policy=policy)
        self.assertEqual(result.placement, self.staged)
        self.assertTrue(result.report['confirmation']['summary']['accepted'])
        self.assertEqual(len(result.report['confirmation']['visits']), 64)

    def test_incorrect_candidates_are_excluded_and_all_fail_has_report(self):
        original = self.exe._call
        def call(*args):
            return 0 if self.prepared[-1] == self.staged else original(*args)
        with patch.object(self.exe, '_call', side_effect=call):
            result = self.tune()
        self.assertEqual(result.report['candidates'][1]['status'], 'incorrect')
        self.assertEqual(result.placement, self.direct)
        with patch.object(self.exe, '_call', return_value=0):
            with self.assertRaises(TransferTuningError) as error: self.tune()
        self.assertTrue(all(r['status'] == 'incorrect' for r in error.exception.report['candidates']))

    def test_replay_poison_detects_staged_no_write_after_initial_success(self):
        original = self.exe._call
        calls = 0
        def call(*args):
            nonlocal calls
            calls += 1
            return original(*args) if calls <= 2 else 0
        with patch.object(self.exe, '_call', side_effect=call):
            with self.assertRaises(TransferTuningError): self.tune(placements=(self.staged,))

    def test_failures_stop_without_poisoned_runtime_reuse(self):
        with patch.object(self.exe, '_call', side_effect=RuntimeError('kernel fault')):
            with self.assertRaises(TransferTuningError) as error: self.tune()
        self.assertEqual(error.exception.report['candidates'][0]['status'], 'failed')
        self.assertEqual(error.exception.report['candidates'][1]['status'], 'pending')
        self.assertIn('kernel fault', error.exception.report['candidates'][0]['reason'])
        self.assertIsNone(error.exception.report['selected_index'])

    def test_invalid_inputs_fail_before_allocation(self):
        for kw in (dict(rounds=1), dict(repetitions=0), dict(warmups=-1), dict(max_candidates=True),
                   dict(rtol=float('nan')), dict(max_seconds=0), dict(environment={}),
                   dict(workspace=()), dict(workspace=self.ref), dict(outputs=(self.x,)),
                   dict(placements=(self.direct,)), dict(pool_limit=-1)):
            # Caller-only is valid; remove its required scratch for this case.
            if kw == dict(placements=(self.direct,)): kw['workspace'] = None
            with self.subTest(kw=kw), patch.object(self.pool, 'zeros', side_effect=AssertionError('allocation')):
                with self.assertRaises((TypeError, ValueError)): self.tune(**kw)
        for p in ((TransferPlacement(inputs=('missing',)),),
                  (TransferPlacement(), self.staged)):
            with self.assertRaises((TypeError, ValueError)): self.tune(placements=p)

    def test_pending_runtime_is_rejected_before_output_mutation(self):
        event, release = self.blocker(self.async_runtime)
        self.out.fill(7)
        try:
            with self.assertRaises(TimeoutError): self.tune()
            np.testing.assert_array_equal(self.out, 7)
        finally:
            release.set()
            event.wait(3)

    def test_budget_skips_are_reported(self):
        result = self.tune(max_candidates=1)
        self.assertEqual(result.report['candidates'][1]['status'], 'budget-skipped')
        self.assertEqual(result.placement, self.direct)
        with self.assertRaises(ValueError): self.tune(max_candidates=1, policy=ConfirmationPolicy(1))

    def test_partial_round_uses_only_common_samples_and_retains_extra(self):
        with patch('aks.placement_tuning._clock', side_effect=lambda: 1000 if len(self.prepared) >= 7 else 0):
            result = self.tune(max_seconds=10)
        rows = result.report['candidates']
        self.assertEqual(result.report['common_rounds'], 2)
        self.assertEqual(sorted(len(r['samples_ns']) for r in rows), [2, 3])
        for row in rows:
            visits = [v for v in row['visits'] if v['phase'] == 'search']
            self.assertTrue(all(v['status'] == 'passed' and len(v['samples_ns']) == 2 for v in visits))
            self.assertEqual(len(visits), len(row['samples_ns']))

    def test_incomplete_confirmation_keeps_reference(self):
        with patch('aks.placement_tuning._clock', side_effect=lambda: 1000 if len(self.prepared) >= 7 else 0):
            result = self.tune(rounds=2, max_seconds=10, policy=ConfirmationPolicy(0, rounds=32))
        self.assertEqual(result.placement, self.direct)
        self.assertFalse(result.report['confirmation']['summary']['complete'])
        self.assertEqual(len(result.report['confirmation']['reference_ns']), 1)

    def test_early_budget_does_not_select_from_one_round(self):
        with patch('aks.placement_tuning._clock', side_effect=lambda: 1000 if len(self.prepared) >= 4 else 0):
            with self.assertRaises(TransferTuningError) as error: self.tune(max_seconds=10)
        self.assertEqual(error.exception.report['common_rounds'], 1)
        self.assertIsNone(error.exception.report['selected_index'])

    def test_multi_output_with_independent_references(self):
        exe = transfer_tests.TransferTests.executable(self, outputs=2)
        exe.library, exe.metadata = self.exe.library, self.exe.metadata
        second = np.empty_like(self.out)
        result = tune_transfer(exe, {'x': self.x}, runtime=self.async_runtime,
            memory_pool=self.pool, outputs=(self.out, second), reference=(self.ref, self.x * 3),
            rtol=0, atol=0, environment={'buffers': 'mocked'},
            placements=(TransferPlacement((), (1,)), TransferPlacement(('x',), (0,))),
            rounds=2, repetitions=1, warmups=0)
        result.submit().wait(3)
        np.testing.assert_array_equal(self.out, self.ref)
        np.testing.assert_array_equal(second, self.x * 3)

    def test_bad_timer_retains_failure_and_does_not_select(self):
        with patch('aks.placement_tuning._clock_ns', return_value=1):
            with self.assertRaises(TransferTuningError) as error: self.tune()
        self.assertEqual(error.exception.report['candidates'][0]['status'], 'failed')
        self.assertIn('timer', error.exception.report['candidates'][0]['reason'])


if __name__ == '__main__':
    unittest.main()
