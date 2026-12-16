"""Mutable group tuning state, evidence and restoration contracts."""
import copy
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (GroupScheduleConfig, GroupTuningDatabase, KernelGroup, Schedule,
                 restore_group_tuning, tune_group, tune_group_cached)
from aks.group_policy import validate_group_report
from aks.group_tuning_state import GroupTuningState
from aks.tuning import _buffers
from test_memory_access import memory_kernel, internal_executable
from test_atomic_memory import CC, HAVE_LLVM, NATIVE, host_function
from aks.lowering import lower
import test_group_tuning


def fixture(operation='add', shape=(3,)):
    kernel = memory_kernel(operation, shape=shape)
    group = KernelGroup('mutable_pair', (kernel, kernel))
    values = np.array(np.arange(np.prod(shape), dtype='i4').reshape(shape) + 5, dtype='i4')
    initial = values.copy()
    inputs = (dict(buffer=values), dict(buffer=values))
    outputs = ((np.array(-1, 'i4'),), (np.array(-2, 'i4'),))
    refs, input_refs = {}, {}
    for count in (1, 3):
        after = initial.copy()
        if operation == 'add':
            after.flat[0] += 2*count
            refs[count] = ((np.array(initial.flat[0]+2*count-2, 'i4'),),
                           (np.array(initial.flat[0]+2*count-1, 'i4'),))
        else:
            after.flat[0] = 1
            refs[count] = ((np.array(0, 'i4'),), (np.array(0, 'i4'),))
        input_refs[count] = (dict(buffer=after.copy()), dict(buffer=after.copy()))
    return group, inputs, outputs, refs, input_refs, initial


class MutableTuningStateTests(unittest.TestCase):
    def state(self, **options):
        group, inputs, outputs, refs, input_refs, initial = fixture()
        opts = dict(repetitions=3, input_reference=input_refs)
        opts.update(options)
        return GroupTuningState(group, inputs, outputs, refs, **opts)

    def test_all_writes_reset_and_validate_including_untouched_bytes(self):
        state = self.state()
        self.assertEqual(state.snapshot_bytes, 20)
        self.assertEqual(state.report['protocol'], 'reset-writable-views-before-batch-v2')
        self.assertEqual(state.plan.stages, ((0,), (1,)))
        self.assertIn('write-after-write', state.plan.edges[0].reasons)
        state.modified_inputs[0][:] = state.input_references[3][0]
        for out, ref in zip(state.flat_outputs, state.references[3]): out[...] = ref
        state.validate(3, 0, 0)
        state.modified_inputs[0][2] = -1
        with self.assertRaises(AssertionError): state.validate(3, 0, 0)
        state.reset()
        np.testing.assert_array_equal(state.modified_inputs[0], [5, 6, 7])
        state.restore()
        self.assertEqual([int(a) for a in state.flat_outputs], [-1, -2])

    def test_missing_malformed_aliased_references_and_snapshot_limit(self):
        for refs in (None, {}, {True: ()}, {1: (), 3: ()}):
            with self.subTest(refs=refs), self.assertRaisesRegex(ValueError, 'input_reference'):
                self.state(input_reference=refs)
        with self.assertRaisesRegex(ValueError, 'snapshot_limit'): self.state(snapshot_limit=19)
        group, inputs, outputs, refs, input_refs, _ = fixture()
        input_refs[1][0]['buffer'] = inputs[0]['buffer']
        with self.assertRaisesRegex(ValueError, 'alias'):
            GroupTuningState(group, inputs, outputs, refs, repetitions=3, input_reference=input_refs)
        with self.assertRaisesRegex(ValueError, 'explicit references'):
            GroupTuningState(group, inputs, outputs, refs[1], repetitions=3, input_reference=input_refs)
        inputs[0]['buffer'].flags.writeable = False
        with self.assertRaisesRegex(ValueError, 'writable'):
            GroupTuningState(group, inputs, outputs, refs, repetitions=3, input_reference=input_refs)

    def test_write_only_dependencies_preserve_untouched_bytes(self):
        group, inputs, outputs, refs, input_refs, initial = fixture('store')
        state = GroupTuningState(group, inputs, outputs, refs, repetitions=3, input_reference=input_refs)
        self.assertEqual(state.plan.edges[0].reasons, ('write-after-write',))
        inputs[0]['buffer'].fill(-9)
        state.restore()
        np.testing.assert_array_equal(inputs[0]['buffer'], initial)

    def test_immutable_single_kernel_tuner_does_not_silently_mutate_inputs(self):
        graph = memory_kernel()
        with self.assertRaisesRegex(ValueError, 'state-aware tuning'):
            _buffers(graph, dict(buffer=np.ones(3, 'i4')), None, (np.array(1, 'i4'),))


class MutableGroupTuningTests(unittest.TestCase):
    def setUp(self):
        self.f = test_group_tuning.GroupTuningTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        (self.group, self.inputs, self.outputs, self.refs,
         self.input_refs, self.initial) = fixture()

    def search(self, **options):
        opts = dict(group=self.group, inputs=self.inputs, outputs=self.outputs,
                    reference=self.refs, input_reference=self.input_refs)
        opts.update(options)
        return self.f.search(**opts)

    def assert_restored(self):
        np.testing.assert_array_equal(self.inputs[0]['buffer'], self.initial)
        self.assertEqual([int(row[0]) for row in self.outputs], [-1, -2])

    def test_candidates_share_initial_state_and_result_is_normal_replay(self):
        result = self.search()
        self.assert_restored()
        for values in self.f.measured_initial: np.testing.assert_array_equal(values[0], self.initial)
        validate_group_report(result.report)
        self.assertEqual(result.report['context']['dependency_plan']['stages'], [[0], [1]])
        self.assertEqual([int(row[0]) for row in result()], [5, 6])
        np.testing.assert_array_equal(self.inputs[0]['buffer'], [7, 6, 7])
        self.assertFalse(self.f.fixture.errors)

    def test_wrong_input_reference_or_partial_failure_restores_every_buffer(self):
        wrong = copy.deepcopy(self.input_refs)
        wrong[3][0]['buffer'][2] = -10
        with self.assertRaises(AssertionError): self.search(input_reference=wrong)
        self.assert_restored()
        def fail(call, count):
            call()
            raise RuntimeError('partial measurement failure')
        with patch('aks.native_timing.NativeTimer.measure', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'partial measurement'): self.search()
        self.assert_restored()

    def test_restore_checks_mutations_without_retiming(self):
        result = self.search()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'mutable.json'
            result.save(path)
            with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('retiming')):
                loaded = restore_group_tuning(path, self.group, self.inputs, self.f.configs,
                    compiler=self.f.compiler, pool=self.f.pool, reference=self.refs,
                    input_reference=self.input_refs, outputs=self.outputs, rtol=0, atol=0,
                    environment={'memory': 'portable-reference-test-only'}, rounds=4,
                    repetitions=3, warmups=1, parallel_entry='python', target=self.f.pool.target)
            self.assertTrue(loaded.reused)
            self.assert_restored()
            self.assertEqual([int(row[0]) for row in loaded()], [5, 6])

    def test_report_cannot_erase_mutations_or_dependencies(self):
        report = self.search().report
        mutations = [
            lambda r: r['state_policy'].update(protocol='reset-output-views-before-batch-v1'),
            lambda r: r['state_policy'].update(snapshot_bytes=8),
            lambda r: r['state_policy'].update(modified_inputs=[[], []]),
            lambda r: r['context']['dependency_plan'].update(edges=[], stages=[[0, 1]]),
            lambda r: r['context']['bindings']['views'][0].update(writeable=False),
        ]
        for mutate in mutations:
            changed = copy.deepcopy(report)
            mutate(changed)
            with self.subTest(mutation=mutations.index(mutate)), self.assertRaises(ValueError):
                validate_group_report(changed)

    def test_scalar_mutation_cannot_be_a_policy_key(self):
        self.group, self.inputs, self.outputs, self.refs, self.input_refs, self.initial = fixture(shape=())
        with self.assertRaisesRegex(ValueError, 'key inputs cannot be modified'):
            self.search(key_inputs=(('buffer',), ()))
        self.assert_restored()

    def test_cached_policy_restores_and_rechecks_modified_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            database = GroupTuningDatabase(Path(directory)/'mutable.sqlite')
            options = dict(compiler=self.f.compiler, pool=self.f.pool, reference=self.refs,
                           input_reference=self.input_refs, outputs=self.outputs, rtol=0, atol=0,
                           environment={'memory': 'portable-reference-test-only'}, rounds=4,
                           repetitions=3, warmups=1, parallel_entry='python', target=self.f.pool.target)
            first = tune_group_cached(self.group, self.inputs, self.f.configs, database=database, **options)
            second = tune_group_cached(self.group, self.inputs, self.f.configs, database=database, **options)
            self.assertFalse(first.reused)
            self.assertTrue(second.reused)
            self.assert_restored()
            wrong = copy.deepcopy(self.input_refs)
            wrong[1][0]['buffer'][1] += 1
            with self.assertRaises(AssertionError):
                tune_group_cached(self.group, self.inputs, self.f.configs, database=database,
                                  **{**options, 'input_reference': wrong})
            self.assert_restored()

    @unittest.skipUnless((CC and HAVE_LLVM) or NATIVE, 'host C and LLVM required')
    def test_real_host_kernels_tune_without_corrupting_caller_state(self):
        with ExitStack() as stack:
            def build(graph, *, schedule, backend, target, pool=None):
                function = stack.enter_context(host_function(lower(graph, schedule), backend))
                executable = internal_executable(graph, function)
                executable.library = Path('host-mutable-tuning.so')
                executable.test_duration = 100 if backend == 'c' else 200
                return executable
            with patch.object(self.f.compiler, 'build', side_effect=build):
                result = self.search()
                validate_group_report(result.report)
                self.assert_restored()
                self.assertEqual([int(row[0]) for row in result()], [5, 6])
                np.testing.assert_array_equal(self.inputs[0]['buffer'], [7, 6, 7])
                self.assertEqual([int(row[0]) for row in result()], [7, 8])
        # Kernels execute native host code; graph dispatch and timing use test fixtures.


@unittest.skipUnless(NATIVE, 'scheduled native compiler and pool required')
class NativeMutableTuningTests(unittest.TestCase):
    def test_real_group_timer_checks_consecutive_mutations_and_restore(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        group, inputs, outputs, refs, input_refs, initial = fixture()
        compiler = Compiler()
        configs = tuple(GroupScheduleConfig((Schedule(),)*2, b, 'static') for b in ('llvm', 'c'))
        with NativePool(2, compiler=compiler) as pool:
            result = tune_group(group, inputs, configs, compiler=compiler, pool=pool,
                outputs=outputs, reference=refs, input_reference=input_refs, rtol=0, atol=0,
                environment={'scope': 'mutable-group-correctness-only'}, repetitions=3,
                rounds=2, warmups=1, objective='native')
            validate_group_report(result.report)
            np.testing.assert_array_equal(inputs[0]['buffer'], initial)
            self.assertEqual([int(row[0]) for row in result()], [5, 6])
            np.testing.assert_array_equal(inputs[0]['buffer'], [7, 6, 7])


if __name__ == '__main__': unittest.main()
