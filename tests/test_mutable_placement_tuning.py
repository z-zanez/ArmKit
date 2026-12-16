"""Mutable transfer search with real async copies and synthetic host timing."""
import copy
import ctypes
import gc
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (ConfirmationPolicy, PlacementDatabase, Schedule, TransferCandidate,
                 TransferPlacement, TransferTuningError, restore_joint_transfer,
                 restore_transfer, tune_transfer, tune_transfer_cached, tune_transfer_candidates)
from aks.lowering import lower
from aks.placement_policy import validate_joint_transfer_report, validate_transfer_report
from test_atomic_memory import CC, HAVE_LLVM, NATIVE, host_function
from test_memory_access import internal_executable, memory_kernel
import test_transfer


class MutablePlacementTuningTests(unittest.TestCase):
    runtime = test_transfer.TransferTests.runtime
    blocker = test_transfer.TransferTests.blocker

    def setUp(self):
        test_transfer.TransferTests.setUp(self)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.values = np.array([5, 6, 7], 'i4')
        self.out = np.array(-8, 'i4')
        self.calls = []
        def call(inputs, outputs, strides, scratch):
            values = np.ctypeslib.as_array(ctypes.cast(inputs[0], ctypes.POINTER(ctypes.c_int32)), (3,))
            result = ctypes.cast(outputs[0], ctypes.POINTER(ctypes.c_int32))
            self.calls.append(int(values[0]))
            result[0] = int(values[0])
            values[0] += 1
            return 0
        self.exe = internal_executable(memory_kernel(), call)
        self.exe.library = Path(__file__)
        self.exe._check_target = lambda target=None: None
        self.async_runtime = self.runtime()
        self.direct = TransferPlacement((), (), 'pool')
        self.staged = TransferPlacement(('buffer',), (0,), 'pool')
        self.tick = 0
        def clock():
            self.tick += 100
            return self.tick
        timer = patch('aks.placement_tuning._clock_ns', side_effect=clock)
        timer.start()
        self.addCleanup(timer.stop)

    def options(self, **changes):
        options = dict(runtime=self.async_runtime, memory_pool=self.pool, outputs=(self.out,),
            reference={1: (np.array(5, 'i4'),)}, input_reference={1: dict(buffer=np.array([6, 6, 7], 'i4'))},
            rtol=0, atol=0, environment={'scope': 'synthetic-mutable-placement'},
            placements=(self.direct, self.staged), rounds=2, repetitions=3, warmups=1)
        options.update(changes)
        return options

    def search(self, **changes):
        return tune_transfer(self.exe, dict(buffer=self.values), **self.options(**changes))

    def restore_options(self, **changes):
        options = self.options(**changes)
        for name in ('rounds', 'repetitions', 'warmups'): options.pop(name)
        return options

    def assert_restored(self):
        np.testing.assert_array_equal(self.values, [5, 6, 7])
        self.assertEqual(int(self.out), -8)

    def test_independent_replays_costs_confirmation_and_ordinary_result(self):
        result = self.search(policy=ConfirmationPolicy(1, rounds=32))
        self.assert_restored()
        self.assertEqual(set(self.calls), {5})
        report = result.report
        validate_transfer_report(report)
        self.assertEqual(report['state_policy']['references'], [1])
        staged = report['candidates'][1]
        self.assertEqual((staged['copy_bytes'], staged['operation_count'], staged['pool_bytes']), (28, 4, 8192))
        result.submit().wait(3)
        result.submit().wait(3)
        np.testing.assert_array_equal(self.values, [7, 6, 7])
        self.assertEqual(int(self.out), 6)

    def test_staged_winner_replays_live_caller_inputs(self):
        result = self.search(placements=(self.staged,))
        self.assert_restored()
        self.values[0] = 20
        result.submit().wait(3)
        np.testing.assert_array_equal(self.values, [21, 6, 7])
        self.assertEqual(int(self.out), 20)

    def test_writeback_counts_against_queue_capacity(self):
        result = self.search(runtime=self.runtime(max_pending=3))
        self.assertEqual(result.placement, self.direct)
        self.assertEqual(result.report['candidates'][1]['status'], 'capacity-skipped')
        validate_transfer_report(result.report)
        self.assert_restored()

    def test_resealed_reports_cannot_hide_mutation_or_writeback(self):
        original = self.search().report
        for change in (lambda r: r.pop('state_policy'),
                       lambda r: r['state_policy'].update(references=[1, 3]),
                       lambda r: r['state_policy'].update(snapshot_bytes=4),
                       lambda r: r['context']['bindings']['views'][0].update(writeable=False),
                       lambda r: r['candidates'][1].update(copy_bytes=16),
                       lambda r: r['candidates'][1].update(operation_count=3)):
            report = copy.deepcopy(original)
            change(report)
            with self.assertRaises(ValueError): validate_transfer_report(report)

    def test_invalid_references_budget_and_scratch_alias_reject_without_allocating(self):
        for options in (dict(input_reference=None), dict(snapshot_limit=15),
                        dict(reference={1: (self.out,)}),
                        dict(input_reference={1: dict(buffer=self.values)})):
            with patch.object(self.pool, 'zeros', side_effect=AssertionError('allocated')):
                with self.assertRaises(ValueError): self.search(**options)
            self.assert_restored()
        options = self.options()
        options['workspace'] = options['input_reference'][1]['buffer'].view('u1')
        with self.assertRaises(ValueError):
            tune_transfer(self.exe, dict(buffer=self.values), **options)
        self.assert_restored()

    def test_failed_or_incorrect_execution_restores_caller(self):
        original = self.exe._call
        for failure in (False, True):
            def call(*args):
                original(*args)
                values = ctypes.cast(args[0][0], ctypes.POINTER(ctypes.c_int32))
                values[2] = -99
                if failure: raise RuntimeError('partial-update failure')
                return 0
            for placement in (self.direct, self.staged):
                with self.subTest(failure=failure, placement=placement), patch.object(self.exe, '_call', side_effect=call):
                    with self.assertRaises(TransferTuningError):
                        self.search(runtime=self.runtime(), placements=(placement,))
                self.assert_restored()

    def test_pending_runtime_rejects_before_snapshot_or_restore(self):
        gate, release = self.blocker(self.async_runtime)
        try:
            with patch('aks.tuning_state.mutable_state', side_effect=AssertionError('snapshotted')):
                with self.assertRaises(TimeoutError): self.search()
            self.assert_restored()
        finally:
            release.set()
            gate.wait(3)

    def test_restore_and_cache_recheck_inputs_without_timing(self):
        result = self.search()
        path = Path(self.temp.name) / 'placement.json'
        result.save(path)
        with patch('aks.placement_tuning._clock_ns', side_effect=AssertionError('retimed')):
            restored = restore_transfer(path, self.exe, dict(buffer=self.values), **self.restore_options())
        self.assertTrue(restored.reused)
        self.assert_restored()
        bad = {1: dict(buffer=np.array([6, 6, -99], 'i4'))}
        with self.assertRaises(AssertionError):
            restore_transfer(path, self.exe, dict(buffer=self.values), **self.restore_options(input_reference=bad))
        self.assert_restored()
        database = PlacementDatabase(Path(self.temp.name) / 'placement.sqlite')
        def cached(**changes):
            return tune_transfer_cached(self.exe, dict(buffer=self.values), database=database, **self.options(**changes))
        first = cached()
        with patch('aks.placement_tuning._clock_ns', side_effect=AssertionError('retimed')): second = cached()
        self.assertFalse(first.reused)
        self.assertTrue(second.reused)
        self.assertEqual(first.cache_key, second.cache_key)
        self.assertNotEqual(first.cache_key, cached(snapshot_limit=64).cache_key)
        self.assert_restored()

    def test_joint_search_and_restore_use_same_state_protocol(self):
        candidates = tuple(TransferCandidate(self.exe, p) for p in (self.direct, self.staged))
        options = self.options()
        options.pop('placements')
        result = tune_transfer_candidates(candidates, dict(buffer=self.values), **options)
        validate_joint_transfer_report(result.report)
        self.assert_restored()
        path = Path(self.temp.name) / 'joint.json'
        result.save(path)
        for name in ('rounds', 'repetitions', 'warmups'): options.pop(name)
        with patch('aks.placement_tuning._clock_ns', side_effect=AssertionError('retimed')):
            restored = restore_joint_transfer(path, candidates[::-1], dict(buffer=self.values), **options)
        self.assertTrue(restored.reused)
        self.assert_restored()
        restored.submit().wait(3)
        np.testing.assert_array_equal(self.values, [6, 6, 7])

    @unittest.skipUnless((CC and HAVE_LLVM) or NATIVE, 'host C and LLVM required')
    def test_generated_host_backends_through_async_copies(self):
        for backend in ('c', 'llvm'):
            with self.subTest(backend=backend), host_function(lower(self.exe.kernel, Schedule()), backend) as function:
                self.exe._call = function
                result = self.search()
                self.assert_restored()
                result.submit().wait(3)
                np.testing.assert_array_equal(self.values, [6, 6, 7])
                self.values[:] = [5, 6, 7]
                self.out[...] = -8


@unittest.skipUnless(NATIVE and os.environ.get('AKS_MEMORY_TESTS') == '1', 'scheduled native NUMA required')
class NativeMutablePlacementTests(unittest.TestCase):
    def test_both_backends_direct_staged_cache_and_joint_restore(self):
        from aks import AsyncRuntime, NumaAllocator, NumaBufferPool
        from aks.memory import MemoryTopology
        from aks.runtime import Compiler
        cpus = sorted(os.sched_getaffinity(0))
        self.assertGreaterEqual(len(cpus), 2)
        node = next(n.node for n in MemoryTopology.host().nodes if cpus[0] in n.cpus)
        with tempfile.TemporaryDirectory() as directory:
            compiler = Compiler(cache_dir=Path(directory) / 'kernels')
            values, output = np.array([5, 6, 7], 'i4'), np.array(-8, 'i4')
            pool = NumaBufferPool(NumaAllocator(node, budget_bytes=1 << 20))
            with pool, AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[1]) as runtime:
                candidates = []
                options = dict(runtime=runtime, memory_pool=pool, outputs=(output,),
                    reference={1: (np.array(5, 'i4'),)}, input_reference={1: dict(buffer=np.array([6, 6, 7], 'i4'))},
                    rtol=0, atol=0, environment={'scope': 'native-mutable-placement-correctness', 'staging_node': node})
                placements = (TransferPlacement((), ()), TransferPlacement(('buffer',), (0,)))
                for backend in ('c', 'llvm'):
                    exe = compiler.build(memory_kernel(), backend=backend, schedule=Schedule())
                    database = PlacementDatabase(Path(directory) / (backend + '.sqlite'))
                    for hit in (False, True):
                        result = tune_transfer_cached(exe, dict(buffer=values), database=database,
                            placements=placements, rounds=2, repetitions=2, warmups=1, **options)
                        self.assertEqual(result.reused, hit)
                        np.testing.assert_array_equal(values, [5, 6, 7])
                        self.assertEqual(int(output), -8)
                        result.submit().wait(10)
                        np.testing.assert_array_equal(values, [6, 6, 7])
                        self.assertEqual(int(output), 5)
                        values[:] = [5, 6, 7]
                        output[...] = -8
                        del result
                    candidates.extend(TransferCandidate(exe, p) for p in placements)
                result = tune_transfer_candidates(candidates, dict(buffer=values), rounds=2,
                    repetitions=2, warmups=1, **options)
                path = Path(directory) / 'joint.json'
                result.save(path)
                del result
                restored = restore_joint_transfer(path, candidates, dict(buffer=values), **options)
                np.testing.assert_array_equal(values, [5, 6, 7])
                self.assertEqual(int(output), -8)
                restored.submit().wait(10)
                np.testing.assert_array_equal(values, [6, 6, 7])
                del restored
            gc.collect()
            self.assertEqual(pool.allocator.used_bytes, 0)


if __name__ == '__main__': unittest.main()
