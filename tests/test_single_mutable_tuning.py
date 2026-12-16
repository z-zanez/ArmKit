"""Stateful single-kernel search, calibrated batches and cached restoration."""
import copy
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import (NativeBatchPolicy, Schedule, TuningConfig, TuningDatabase,
                 restore_tuning, tune, tune_cached)
from aks.tuning import _validate_report
from aks.tuning_database import _report_key
from aks.lowering import lower
from test_atomic_memory import CC, HAVE_LLVM, NATIVE, host_function
from test_memory_access import internal_executable, memory_kernel
import test_tuning


class SingleMutableTuningTests(unittest.TestCase):
    def setUp(self):
        self.f = test_tuning.TuningTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.f.compiler.build = self.build
        self.kernel = memory_kernel()
        self.values = np.array([5, 6, 7], 'i4')
        self.output = np.array(-8, 'i4')
        self.calls, self.fail_after, self.wrong_after = [], None, None
        self.reference, self.input_reference = self.refs((1, 3))

    def refs(self, counts):
        return ({n: (np.array(5+n-1, 'i4'),) for n in counts},
                {n: dict(buffer=np.array([5+n, 6, 7], 'i4')) for n in counts})

    def build(self, kernel, *, schedule, **kwargs):
        self.f.builds.append(schedule)
        width = schedule.tile[1]
        def prepare(*, outputs, **inputs):
            def call():
                self.calls.append(int(inputs['buffer'][0]))
                self.f.clock += width * 100
                outputs[0][...] = inputs['buffer'][0]
                inputs['buffer'][0] += 1
                if self.wrong_after and len(self.calls) >= self.wrong_after:
                    inputs['buffer'][2] = -100
                if self.fail_after and len(self.calls) >= self.fail_after:
                    raise RuntimeError('partial update')
                return outputs
            return call
        return SimpleNamespace(workspace_bytes=0, library=self.f.library, prepare=prepare)

    def options(self, **changes):
        options = dict(compiler=self.f.compiler, reference=self.reference, input_reference=self.input_reference,
                       outputs=(self.output,), rtol=0, atol=0, environment={'scope': 'synthetic-single-state-test'},
                       target=self.f.target, rounds=2, repetitions=3, warmups=1)
        options.update(changes)
        return options

    def search(self, **changes):
        return tune(self.kernel, dict(buffer=self.values), self.f.configs, **self.options(**changes))

    def assert_restored(self):
        np.testing.assert_array_equal(self.values, [5, 6, 7])
        self.assertEqual(int(self.output), -8)

    def test_equal_state_consecutive_batches_and_normal_selected_call(self):
        result = self.search()
        self.assert_restored()
        self.assertEqual(self.calls[:6], [5] * 6)
        self.assertEqual(self.calls[6:15], [5, 6, 7] * 3)
        self.assertEqual(result.configuration, self.f.configs[2])
        self.assertEqual(result.report['state_policy']['snapshot_bytes'], 16)
        self.assertEqual(result.report['state_policy']['references'], [1, 3])
        _validate_report(result.report)
        for row, config in zip(result.report['candidates'], self.f.configs):
            self.assertEqual(row['samples_ns'], [config.schedule.tile[1] * 100.] * 2)
        self.assertEqual(int(result.call()[0]), 5)
        self.assertEqual(int(result.call()[0]), 6)
        np.testing.assert_array_equal(self.values, [7, 6, 7])

    def test_validation_and_partial_failure_restore_all_writes(self):
        for kind in ('wrong_reference', 'untouched_corruption', 'partial_failure'):
            self.calls.clear()
            options = {}
            if kind == 'wrong_reference':
                refs = copy.deepcopy(self.input_reference)
                refs[3]['buffer'][1] += 1
                options['input_reference'] = refs
            elif kind == 'untouched_corruption': self.wrong_after = 8
            else: self.fail_after = 8
            with self.subTest(kind=kind), self.assertRaises((AssertionError, RuntimeError)):
                self.search(**options)
            self.assert_restored()
            self.fail_after = self.wrong_after = None

    def test_contracts_reject_before_compile(self):
        for changes in (dict(reference=self.reference[1]), dict(input_reference=None),
                        dict(input_reference={1: self.input_reference[1]}), dict(snapshot_limit=15),
                        dict(workspace=self.input_reference[3]['buffer'].view('u1'))):
            with self.subTest(changes=changes), self.assertRaises((ValueError, TypeError)):
                self.search(**changes)
            self.assert_restored()
        self.assertFalse(self.f.builds)

    def test_reports_cannot_erase_mutation_or_reset_contract(self):
        original = self.search().report
        changes = [lambda r: r.pop('state_policy'),
                   lambda r: r['state_policy'].update(snapshot_bytes=4),
                   lambda r: r['state_policy'].update(reset_timed=True),
                   lambda r: r['state_policy'].update(modified_inputs=[[]]),
                   lambda r: r['state_policy'].update(references=[1]),
                   lambda r: r['context']['bindings']['views'][0].update(writeable=False)]
        for change in changes:
            report = copy.deepcopy(original)
            change(report)
            with self.assertRaises(ValueError): _validate_report(report)

    def test_restore_rechecks_every_count_and_restores_buffers(self):
        result = self.search()
        path = Path(self.f.temp.name) / 'state.json'
        result.save(path)
        opts = self.options()
        for name in ('rounds', 'repetitions', 'warmups'): opts.pop(name)
        with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('retimed')):
            restored = restore_tuning(path, self.kernel, dict(buffer=self.values), self.f.configs, **opts)
        self.assertTrue(restored.reused)
        self.assert_restored()
        bad = copy.deepcopy(self.input_reference)
        bad[3]['buffer'][2] += 1
        with self.assertRaises(AssertionError):
            restore_tuning(path, self.kernel, dict(buffer=self.values), self.f.configs,
                           **dict(opts, input_reference=bad))
        self.assert_restored()

    def test_cached_search_and_restore_share_state_key(self):
        database = TuningDatabase(Path(self.f.temp.name) / 'state.sqlite')
        def cached(**options):
            return tune_cached(self.kernel, dict(buffer=self.values), self.f.configs,
                               database=database, **self.options(**options))
        first, second = cached(), cached()
        self.assertFalse(first.reused)
        self.assertTrue(second.reused)
        self.assertEqual(first.cache_key, second.cache_key)
        self.assert_restored()
        self.assertNotEqual(first.cache_key, cached(snapshot_limit=64).cache_key)
        bad = copy.deepcopy(self.input_reference)
        bad[3]['buffer'][0] += 1
        with self.assertRaises(AssertionError): cached(input_reference=bad)
        self.assert_restored()

    def test_native_batch_calibration_checks_each_reachable_count(self):
        self.reference, self.input_reference = self.refs((1, 3, 6, 7))
        measured = []
        def measure(call, count):
            measured.append((int(self.values[0]), count))
            before = self.f.clock
            for _ in range(count): call()
            return (self.f.clock - before) / count
        timer = SimpleNamespace(measure=measure,
            evidence=dict(abi=1, clock='CLOCK_MONOTONIC_RAW', path='synthetic-timer', sha256='0'*64))
        with patch('aks.native_timing.NativeTimer', return_value=timer):
            result = self.search(objective='native', batch_policy=NativeBatchPolicy(1_000_000, 7))
        self.assert_restored()
        self.assertTrue(all(value == 5 for value, _ in measured))
        self.assertEqual([r['repetitions'] for r in result.report['calibration']['rounds']], [3, 6, 7])
        self.assertEqual(result.report['state_policy']['references'], [1, 3, 6, 7])
        _validate_report(result.report)
        self.assertEqual(len(_report_key(result.report)), 64)

    def test_early_calibration_cache_restore_checks_only_measured_counts(self):
        self.reference, self.input_reference = self.refs((1, 3, 6, 7))
        # These counts must be supplied for calibration, but are never reached.
        self.input_reference[6]['buffer'][2] = -99
        self.input_reference[7]['buffer'][2] = -99
        measured = []
        def measure(call, count):
            measured.append(count)
            before = self.f.clock
            for _ in range(count): call()
            return (self.f.clock - before) / count
        timer = SimpleNamespace(measure=measure,
            evidence=dict(abi=1, clock='CLOCK_MONOTONIC_RAW', path='synthetic-timer', sha256='0'*64))
        database = TuningDatabase(Path(self.f.temp.name) / 'early.sqlite')
        options = self.options(objective='native', batch_policy=NativeBatchPolicy(1, 7))
        with patch('aks.native_timing.NativeTimer', return_value=timer):
            first = tune_cached(self.kernel, dict(buffer=self.values), self.f.configs,
                                database=database, **options)
        self.assertEqual(set(measured), {3})
        self.assert_restored()
        self.calls.clear()
        with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('retimed')):
            restored = tune_cached(self.kernel, dict(buffer=self.values), self.f.configs,
                                   database=database, **options)
        self.assertTrue(restored.reused)
        self.assertEqual(first.cache_key, restored.cache_key)
        self.assertEqual(self.calls, [5, 5, 6, 7])
        self.assert_restored()

    def test_invalid_kernel_reports_raise_value_error(self):
        original = self.search().report
        for value in ({}, None, [], {'version': 1}, {'version': 2}):
            report = copy.deepcopy(original)
            report['context']['kernel'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'context mismatch'):
                _validate_report(report)

    def test_invalid_policy_keys_reject_before_build(self):
        for keys in (None, ([],), ('buffer', 'buffer'), iter(('buffer',))):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                self.search(key_inputs=keys)
            self.assert_restored()
        self.assertFalse(self.f.builds)

    def test_proposal_search_cache_and_failure_restore(self):
        from aks import TuningProposal, tune_proposed
        def proposer(request):
            self.assertIn('bindings', request.data['context'])
            return TuningProposal(request.digest, '1'*64, (300, 200, 100), applicable=True,
                                  reason='synthetic-order-only')
        database = TuningDatabase(Path(self.f.temp.name) / 'proposed.sqlite')
        def search(callback=proposer):
            return tune_proposed(self.kernel, dict(buffer=self.values), self.f.configs,
                proposer=callback, database=database, **self.options())
        first, second = search(), search()
        self.assertFalse(first.reused)
        self.assertTrue(second.reused)
        _validate_report(second.report)
        self.assert_restored()
        def fail(request):
            self.values[0] = 99
            raise RuntimeError('proposal failed')
        with self.assertRaisesRegex(RuntimeError, 'proposal failed'): search(fail)
        self.assert_restored()

    def test_modified_scalar_cannot_be_a_cache_key(self):
        self.kernel = memory_kernel(shape=())
        self.values = np.array(5, 'i4')
        references = {n: dict(buffer=np.array(5+n, 'i4')) for n in (1, 3)}
        with self.assertRaisesRegex(ValueError, 'key inputs cannot be modified'):
            self.search(input_reference=references, key_inputs=('buffer',))
        self.assertEqual(int(self.values), 5)
        self.assertFalse(self.f.builds)

    def test_one_repetition_needs_one_reference_and_missing_calibration_fails_early(self):
        result = self.search(repetitions=1, reference={1: self.reference[1]},
                             input_reference={1: self.input_reference[1]})
        self.assertEqual(result.report['state_policy']['references'], [1])
        self.assert_restored()
        builds = len(self.f.builds)
        with self.assertRaisesRegex(ValueError, 'reference counts'):
            self.search(objective='native', batch_policy=NativeBatchPolicy(1000, 7))
        self.assertEqual(len(self.f.builds), builds)
        self.assert_restored()

    @unittest.skipUnless((CC and HAVE_LLVM) or NATIVE, 'host C and LLVM required')
    def test_source_tutorial_compiles_and_executes_both_backends(self):
        from aks import kernel
        from aks.source_memory import buffer_input
        from examples.source_mutable_tuning import update
        graph = kernel(update).trace(buffer_input('buffer', (3,), 'i32'))
        for backend in ('c', 'llvm'):
            with self.subTest(backend=backend), host_function(lower(graph), backend) as function:
                exe = internal_executable(graph, function)
                values = np.array([5, 19, 23], 'i4')
                call = exe.prepare(buffer=values)
                self.assertEqual(int(call()[0]), 5)
                self.assertEqual(int(call()[0]), 6)
                np.testing.assert_array_equal(values, [7, 19, 23])

    @unittest.skipUnless((CC and HAVE_LLVM) or NATIVE, 'host C and LLVM required')
    def test_real_host_generated_kernels(self):
        with ExitStack() as stack:
            def build(graph, *, schedule, backend, **options):
                function = stack.enter_context(host_function(lower(graph, schedule), backend))
                exe = internal_executable(graph, function)
                exe.library = self.f.library
                original_prepare = exe.prepare
                def prepare(**bindings):
                    prepared = original_prepare(**bindings)
                    def call():
                        result = prepared()
                        self.f.clock += 100
                        return result
                    return call
                exe.prepare = prepare
                return exe
            self.f.compiler.build = build
            self.f.configs = tuple(TuningConfig(Schedule(), backend) for backend in ('c', 'llvm'))
            result = self.search()
            self.assert_restored()
            self.assertEqual(int(result.call()[0]), 5)
            np.testing.assert_array_equal(self.values, [6, 6, 7])


@unittest.skipUnless(NATIVE, 'scheduled native compiler required')
class NativeSingleMutableTuningTests(unittest.TestCase):
    def test_native_timer_and_restoration_both_backends(self):
        import tempfile
        from aks.runtime import Compiler
        compiler = Compiler()
        kernel = memory_kernel()
        values, output = np.array([5, 6, 7], 'i4'), np.array(-8, 'i4')
        refs = {n: (np.array(5+n-1, 'i4'),) for n in (1, 3)}
        inputs = {n: dict(buffer=np.array([5+n, 6, 7], 'i4')) for n in (1, 3)}
        configs = tuple(TuningConfig(Schedule(), backend) for backend in ('c', 'llvm'))
        options = dict(compiler=compiler, outputs=(output,), reference=refs, input_reference=inputs,
                       rtol=0, atol=0, environment={'scope': 'native-single-state-correctness'}, objective='native')
        result = tune(kernel, dict(buffer=values), configs, rounds=2, repetitions=3, warmups=1, **options)
        _validate_report(result.report)
        np.testing.assert_array_equal(values, [5, 6, 7])
        self.assertEqual(int(output), -8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            result.save(path)
            restored = restore_tuning(path, kernel, dict(buffer=values), configs, **options)
            self.assertTrue(restored.reused)
            np.testing.assert_array_equal(values, [5, 6, 7])
            self.assertEqual(int(restored.call()[0]), 5)
            np.testing.assert_array_equal(values, [6, 6, 7])


if __name__ == '__main__': unittest.main()
