"""Whole-group selection logic; callback clocks are NOT performance evidence."""

from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (ConfirmationPolicy, GroupScheduleConfig, Kernel, KernelGroup,
                 Schedule, input_tensor, tune_group)
from aks.group_tuning_state import GroupTuningState, binding_layout
from aks.tuning_rounds import paired_rounds
from test_auto_schedule import TARGET
import test_group


def inplace_configurations(target):
    schedule = Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1))
    return tuple(GroupScheduleConfig((schedule,), backend, policy)
                 for backend in ('llvm', 'c') for policy in ('static', 'ready'))


class GroupStateTests(unittest.TestCase):
    def fixture(self):
        x = np.arange(8, dtype='f4')
        tensor = input_tensor('x', (8,))
        group = KernelGroup('steps', (Kernel('step', tensor+1),))
        return group, (dict(x=x),), ((x,),), x.copy()

    def test_inplace_counts_readonly_alias_and_initial_restore(self):
        group, inputs, outputs, initial = self.fixture()
        readonly = inputs[0]['x'].view()
        readonly.flags.writeable = False
        refs = {1: ((initial+1,),), 4: ((initial+4,),)}
        state = GroupTuningState(group, (dict(x=readonly),), outputs, refs, repetitions=4)
        self.assertEqual(state.report['poison_output_indices'], [])
        outputs[0][0][...] += 4
        state.validate(4, 0, 0)
        state.reset()
        np.testing.assert_array_equal(outputs[0][0], initial)
        self.assertFalse(readonly.flags.writeable)

    def test_strided_partially_overlapping_outputs_restore_exact_bytes(self):
        data = np.arange(20, dtype='f4')
        original = data.copy()
        a, b = data[2:10:2], data[8:0:-2]
        tensor = input_tensor('x', (4,))
        group = KernelGroup('overlap', (Kernel('a', tensor+1), Kernel('b', tensor+2)))
        inputs, outputs = (dict(x=a), dict(x=b)), ((a,), (b,))
        ref = ((a.copy()+3,), (b.copy()+3,))
        state = GroupTuningState(group, inputs, outputs, {1: ref, 2: ref}, repetitions=2)
        self.assertEqual(state.snapshot_bytes, a.nbytes+b.nbytes)
        a.fill(77)
        b.fill(33)
        state.restore()
        np.testing.assert_array_equal(data, original)
        self.assertIn('write-after-write', state.plan.edges[0].reasons)

    def test_disjoint_poison_and_contract_rejections(self):
        group, inputs, inplace, initial = self.fixture()
        out = ((np.zeros_like(initial),),)
        ref = ((initial+1,),)
        state = GroupTuningState(group, inputs, out, ref, repetitions=4)
        state.reset()
        self.assertTrue(np.isnan(out[0][0]).all())
        np.testing.assert_array_equal(inputs[0]['x'], initial)
        state.restore()
        np.testing.assert_array_equal(out[0][0], 0)
        for references in (ref, {1: ref}, {1: ref, 4: ref, 7: ref}, {True: ref, 4: ref}):
            with self.assertRaises(ValueError):
                GroupTuningState(group, inputs, inplace, references, repetitions=4)
        with self.assertRaisesRegex(ValueError, 'alias'):
            GroupTuningState(group, inputs, out, inplace, repetitions=4)
        with self.assertRaisesRegex(ValueError, 'snapshot_limit'):
            GroupTuningState(group, inputs, out, ref, repetitions=4, snapshot_limit=31)
        out[0][0].shape = (2, 4)
        with self.assertRaisesRegex(ValueError, 'metadata'): state.restore()

    def test_layout_identity_ignores_allocator_order_but_keeps_aliases(self):
        first = np.zeros(40, 'f4')
        left = (first[2:10:2], first[7:0:-2], first[25:30])
        second = np.zeros(40, 'f4')
        right = (second[22:30:2], second[27:20:-2], second[5:10])
        self.assertEqual(binding_layout(left), binding_layout(right))
        changed = (right[0].copy(), right[1].copy(), right[2])
        self.assertNotEqual(binding_layout(left), binding_layout(changed))


class GroupTuningTests(unittest.TestCase):
    def test_native_inplace_configurations_lower_at_verified_vector_lengths(self):
        from aks import Target
        from aks.runtime import Compiler
        compiler = Compiler.__new__(Compiler)
        compiler.identity = {'triple': 'aarch64-linux-gnu', 'version': 'BiSheng LLVM 17.0.6'}
        x = input_tensor('x', (31,))
        group = KernelGroup('update', (Kernel('increment', x+1),))
        for bits in (128, 256, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            configs = inplace_configurations(target)
            self.assertEqual(len(configs), 4)
            for config in configs:
                compiler.inspect_group(group, schedules=config.schedules,
                                       backend=config.backend, target=target, workers=2)

    def setUp(self):
        fixture = test_group.GroupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.compiler, self.pool = fixture, fixture.compiler, fixture.pool
        original_build = self.compiler.build
        def build(*args, **kwargs):
            executable = original_build(*args, **kwargs)
            executable.test_duration = 100 if kwargs['backend'] == 'c' else 200
            return executable
        self.compiler.build = build
        self.measured_initial = []
        measured_initial = self.measured_initial
        class Timer:
            evidence = {'test_only': True, 'method': 'reference-callback-synthetic-clock',
                        'abi': 1, 'clock': 'CLOCK_MONOTONIC_RAW',
                        'path': 'synthetic-timing-only.so', 'sha256': 'a'*64}
            def __init__(self, compiler): pass
            def measure(self, call, count):
                if call.original_calls:
                    measured_initial.append(tuple(a.copy() for a in call.original_calls[0].inputs))
                for _ in range(count): call()
                return call.original_calls[0].executable.test_duration if call.original_calls else 1
        for stub in (patch('aks.target.Target.host', return_value=TARGET),
                     patch('aks.group_tuning.file_hash', return_value='f'*64),
                     patch('aks.native_timing.NativeTimer', Timer)):
            stub.start()
            self.addCleanup(stub.stop)
        self.x = np.arange(8, dtype='f4')
        tensor = input_tensor('x', (8,))
        self.group = KernelGroup('pair', (Kernel('first', tensor+1), Kernel('second', tensor*3)))
        self.inputs = (dict(x=self.x), dict(x=self.x))
        self.refs = ((self.x+1,), (self.x*3,))
        self.configs = tuple(GroupScheduleConfig((Schedule(),)*2, b, 'static') for b in ('llvm', 'c'))

    def search(self, **kwargs):
        options = dict(compiler=self.compiler, pool=self.pool, reference=self.refs, rtol=0, atol=0,
                       environment={'memory': 'portable-reference-test-only'}, rounds=4,
                       repetitions=3, warmups=1, parallel_entry='python', target=TARGET)
        group = kwargs.pop('group', self.group)
        inputs = kwargs.pop('inputs', self.inputs)
        configs = kwargs.pop('configurations', self.configs)
        options.update(kwargs)
        return tune_group(group, inputs, configs, **options)

    def test_complete_graph_selection_order_report_and_ordinary_replay(self):
        outputs = tuple((np.full_like(self.x, -99),) for _ in range(2))
        result = self.search(outputs=outputs)
        report = result.report
        self.assertEqual(report['selected'], 1)
        self.assertEqual(report['order'], [[0, 1], [1, 0], [1, 0], [0, 1]])
        self.assertEqual(report['candidates'][1]['samples_ns'], [100]*4)
        self.assertEqual(report['format'], 'aks-group-tuning')
        self.assertEqual(report['context']['group']['format'], 'aks-kernel-group')
        self.assertNotIn('kernel', report['context'])
        self.assertFalse(report['release_accepted'])
        self.assertEqual(report['workspace_policy']['mode'], 'shared-automatic')
        for out in outputs: np.testing.assert_array_equal(out[0], -99)
        report['selected'] = 0
        self.assertEqual(result.report['selected'], 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'group.json'
            result.save(path)
            saved = json.loads(path.read_text('utf-8'))
            self.assertEqual(saved['report'], result.report)
            self.assertEqual(len(saved['sha256']), 64)
            with self.assertRaises(FileExistsError): result.save(path)
        self.x.fill(2)
        actual = result()
        np.testing.assert_array_equal(actual[0][0], 3)
        np.testing.assert_array_equal(actual[1][0], 6)
        self.assertFalse(self.fixture.errors)

    def test_dependent_stateful_graph_uses_same_liveins_every_sample(self):
        original = self.x.copy()
        y = np.full_like(self.x, -71)
        inputs, outputs = (dict(x=self.x), dict(x=y)), ((y,), (self.x,))
        after1 = (original+1)*3
        after2 = (after1+1)*3
        after3 = (after2+1)*3
        refs = {1: ((original+1,), (after1,)), 3: ((after2+1,), (after3,))}
        result = self.search(inputs=inputs, outputs=outputs, reference=refs)
        np.testing.assert_array_equal(self.x, original)
        np.testing.assert_array_equal(y, -71)
        for values in self.measured_initial: np.testing.assert_array_equal(values[0], original)
        self.assertEqual(result.report['context']['dependency_plan']['stages'], [[0], [1]])
        result()
        np.testing.assert_array_equal(self.x, after1)
        result()
        np.testing.assert_array_equal(self.x, after2)

    def test_confirmation_selects_only_confirmed_candidate(self):
        result = self.search(policy=ConfirmationPolicy(0, rounds=32))
        self.assertEqual(result.report['selected'], 1)
        self.assertTrue(result.report['confirmation']['summary']['accepted'])
        result = self.search(policy=ConfirmationPolicy(0, min_speedup=3, rounds=32))
        self.assertEqual(result.report['selected'], 0)
        self.assertFalse(result.report['confirmation']['summary']['accepted'])

    def test_wrong_candidate_aborts_and_restores_buffers(self):
        outputs = tuple((np.full_like(self.x, 19),) for _ in range(2))
        with self.assertRaises(AssertionError):
            self.search(outputs=outputs, reference=((self.x+77,), self.refs[1]))
        self.assertFalse(self.measured_initial)
        for out in outputs: np.testing.assert_array_equal(out[0], 19)

    def test_wrong_repetition_reference_aborts_and_restores(self):
        outputs = tuple((np.full_like(self.x, 19),) for _ in range(2))
        with self.assertRaises(AssertionError):
            self.search(outputs=outputs, reference={1: self.refs, 3: ((self.x+2,), self.refs[1])})
        for out in outputs: np.testing.assert_array_equal(out[0], 19)

    def test_shared_workspace_preflight_budget_and_no_retained_candidate_sum(self):
        group = KernelGroup('matrices', (test_group.matrix('a', 3, 5, 7),)*2)
        inputs = (dict(a=np.ones((3, 7), 'f4'), b=np.ones((7, 5), 'f4')),)*2
        refs = ((np.full((3, 5), 7, 'f4'),),)*2
        base = Schedule(matrix_engine='sme')
        configs = tuple(GroupScheduleConfig((base,)*2, b, 'static') for b in ('llvm', 'c'))
        size = self.compiler.inspect_group(group, schedules=base, target=TARGET, workers=2).workspace_bytes
        result = self.search(group=group, inputs=inputs, reference=refs, configurations=configs,
                             workspace_limit=size)
        self.assertEqual(result.report['retained_workspace_bytes'], size)
        self.assertEqual(len([r for r in result.report['candidates'] if r['status']=='measured']), 2)
        scratch = np.empty(size, 'u1')
        result = self.search(group=group, inputs=inputs, reference=refs, configurations=configs,
                             workspace_limit=size, workspace=scratch)
        self.assertEqual(result.report['workspace_policy']['mode'], 'shared-caller')
        before = len(self.fixture.compiled)
        with self.assertRaisesRegex(RuntimeError, 'no group tuning candidate'):
            self.search(group=group, inputs=inputs, reference=refs, configurations=configs,
                        workspace_limit=size-1)
        self.assertEqual(len(self.fixture.compiled), before)

    def test_configuration_validation_and_per_member_numerical_contracts(self):
        with self.assertRaisesRegex(ValueError, 'math-mode'):
            bad = GroupScheduleConfig((replace(Schedule(), math_mode='fast'), Schedule()), 'c', 'static')
            self.search(configurations=(self.configs[0], bad))
        for options in (dict(rounds=1), dict(repetitions=True), dict(environment={}),
                        dict(configurations=(self.configs[0],)*2), dict(max_seconds=0),
                        dict(workspace_limit=-1), dict(key_inputs=()), dict(snapshot_limit=0)):
            with self.assertRaises((ValueError, TypeError)): self.search(**options)
        self.assertFalse(self.fixture.compiled)

    def test_checked_entry_and_candidate_limit_are_explicit(self):
        result = self.search(objective='checked', max_candidates=1)
        self.assertEqual(result.report['timing'], 'checked-prepared-host-wall-ns')
        self.assertNotIn('native_timer', result.report)
        self.assertEqual(result.report['candidates'][1]['status'], 'budget-skipped')
        self.assertFalse(self.measured_initial)

    def test_unsupported_candidates_and_cycles_are_not_silently_executed(self):
        inspect = self.compiler.inspect_group
        def selective(*args, **kwargs):
            if kwargs['backend'] == 'llvm': raise NotImplementedError('deliberately unsupported test config')
            return inspect(*args, **kwargs)
        with patch.object(self.compiler, 'inspect_group', side_effect=selective):
            result = self.search()
            self.assertEqual(result.report['selected'], 1)
            self.assertEqual(result.report['candidates'][0]['status'], 'unsupported')
            with self.assertRaisesRegex(RuntimeError, 'reference could not be prepared'):
                self.search(policy=ConfirmationPolicy(0, rounds=32))
        before = len(self.fixture.compiled)
        with self.assertRaisesRegex(ValueError, 'cycle'):
            self.search(dependencies=((0, 1), (1, 0)))
        self.assertEqual(len(self.fixture.compiled), before)

    def test_timeout_restores_state_instead_of_returning_unpaired_winner(self):
        out = tuple((np.full_like(self.x, -33),) for _ in range(2))
        with patch('aks.group_tuning.paired_rounds', side_effect=TimeoutError('incomplete rounds')):
            with self.assertRaises(TimeoutError): self.search(outputs=out)
        for row in out: np.testing.assert_array_equal(row[0], -33)

    def test_native_nonfinite_timing_restores_outputs(self):
        out = tuple((np.full_like(self.x, -33),) for _ in range(2))
        with patch('aks.native_timing.NativeTimer.measure', return_value=float('nan')):
            with self.assertRaisesRegex(RuntimeError, 'nonfinite'): self.search(outputs=out)
        for row in out: np.testing.assert_array_equal(row[0], -33)

    def test_missing_timed_writes_fail_even_after_successful_preparation(self):
        out = tuple((np.full_like(self.x, -33),) for _ in range(2))
        with patch('aks.native_timing.NativeTimer.measure', return_value=100):
            with self.assertRaises(AssertionError): self.search(outputs=out)
        for row in out: np.testing.assert_array_equal(row[0], -33)

    def test_scalar_key_inputs_record_values_and_reject_mutable_keys(self):
        x = input_tensor('x', ())
        group = KernelGroup('scalar', (Kernel('increment', x+1),))
        array = np.array(3, 'f4')
        configs = tuple(GroupScheduleConfig((Schedule(),), b, 'static') for b in ('llvm', 'c'))
        result = self.search(group=group, inputs=(dict(x=array),), reference=((np.asarray(array+1),),),
                             configurations=configs, key_inputs=(('x',),))
        self.assertEqual(result.report['context']['key_inputs'][0]['x']['bytes'], array.tobytes().hex())
        with self.assertRaisesRegex(ValueError, 'key inputs cannot be modified'):
            self.search(group=group, inputs=(dict(x=array),),
                        reference={1: ((np.asarray(array+1),),), 3: ((np.asarray(array+3),),)},
                        outputs=((array,),), configurations=configs, key_inputs=(('x',),))

    def test_empty_group_is_an_actual_submission(self):
        result = self.search(group=KernelGroup('empty', ()), inputs=(), reference=(),
                             configurations=(GroupScheduleConfig((), 'llvm', 'static'),))
        self.assertEqual(result(), ())
        self.assertEqual(result.report['context']['dependency_plan']['count'], 0)
        self.assertEqual(result.report['retained_workspace_bytes'], 0)


class PairedRoundTests(unittest.TestCase):
    def test_whole_round_budget_and_finite_samples(self):
        samples, orders = paired_rounds((3, 7), 4, measure=lambda i: i,
            expired=lambda: False, check_context=lambda: None)
        self.assertEqual(orders, [[3, 7], [7, 3], [7, 3], [3, 7]])
        self.assertEqual(samples, {3: [3]*4, 7: [7]*4})
        with self.assertRaises(TimeoutError):
            paired_rounds((3, 7), 4, measure=lambda i: i, expired=lambda: True, check_context=lambda: None)
        for invalid in (0, float('nan'), float('inf')):
            with self.assertRaises(RuntimeError):
                paired_rounds((3,), 2, measure=lambda i: invalid, expired=lambda: False,
                              check_context=lambda: None)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled group tuning validation required')
class NativeGroupTuningTests(unittest.TestCase):
    def test_mixed_group_native_search_and_compiler_free_program(self):
        from aks import CpuTopology, ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from test_sme_batch import reference
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'group-tuning'
            compiler = Compiler(cache_dir=root/'kernels')
            group, inputs, schedules = test_group.native_fixture()
            refs = tuple((reference(**values),) for values in inputs)
            configs = tuple(GroupScheduleConfig(schedules, backend, policy)
                            for backend in ('llvm', 'c') for policy in ('static', 'ready'))
            outputs = tuple((np.zeros(k.outputs[0].shape, k.outputs[0].dtype.numpy_name),)
                            for k in group.kernels)
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                result = tune_group(group, inputs, configs, compiler=compiler, pool=pool,
                    outputs=outputs, reference=refs, rtol=3e-4, atol=3e-4, rounds=4, repetitions=3,
                    environment={'memory': 'default allocator; scheduled correctness, not HPCKit qualification'})
                self.assertEqual(len([r for r in result.report['candidates'] if r['status']=='measured']), 4)
                result.save(root/'report.json')
                result()
                for out, ref in zip(outputs, refs): np.testing.assert_allclose(out[0], ref[0], rtol=3e-4, atol=3e-4)
                bindings = {f'g{i}_{n}': a for i, values in enumerate(inputs) for n, a in values.items()}
                bindings.update({f'out{i}': out[0] for i, out in enumerate(outputs)})
                directory = export_program(result.prepared, root/'program', bindings=bindings)
                with patch('aks.runtime.Compiler.build', side_effect=AssertionError('recompilation')):
                    with ProgramBundle(directory).prepare(bindings, pool=pool) as loaded:
                        loaded()
                        for out, ref in zip(outputs, refs):
                            np.testing.assert_allclose(out[0], ref[0], rtol=3e-4, atol=3e-4)

    def test_inplace_native_and_checked_batches_on_both_backends(self):
        from aks import CpuTopology, Target
        from aks.pool import NativePool
        from aks.runtime import Compiler
        x = input_tensor('x', (31,))
        group = KernelGroup('update', (Kernel('increment', x+1),))
        data = np.arange(31, dtype='f4')
        initial = data.copy()
        configs = inplace_configurations(Target.host())
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=Path(temporary)/'kernels')
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for objective in ('checked', 'native'):
                    result = tune_group(group, (dict(x=data),), configs, compiler=compiler, pool=pool,
                        outputs=((data,),), reference={1: ((initial+1,),), 5: ((initial+5,),)},
                        repetitions=5, rounds=4, rtol=0, atol=0, objective=objective,
                        environment={'memory': 'default allocator; scheduled in-place correctness'})
                    np.testing.assert_array_equal(data, initial)
                    result()
                    np.testing.assert_array_equal(data, initial+1)
                    data[...] = initial


if __name__ == '__main__': unittest.main()
