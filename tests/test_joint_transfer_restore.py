import copy
import gc
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (ConfirmationPolicy, TransferCandidate, load_joint_transfer_report,
                 load_transfer_report, restore_joint_transfer)
from aks.placement_policy import validate_joint_transfer_report
from aks.tuning import _json
import test_joint_transfer_tuning as joint_tests


class JointTransferRestoreTests(unittest.TestCase):
    def setUp(self):
        self.f = joint_tests.JointTransferTuningTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / 'joint.json'
        result = self.f.tune()
        self.original = result.report
        self.assertFalse(result.reused)
        result.save(self.path)
        del result
        gc.collect()
        self.f.prepare_mock.reset_mock()
        self.f.other_prepare.reset_mock()

    def restore(self, **kw):
        f = self.f
        args = dict(runtime=f.async_runtime, memory_pool=f.pool, outputs=(f.out,),
                    workspace=f.scratch, reference=(f.ref,), rtol=0, atol=0,
                    environment={'buffers': 'test-mocked'})
        args.update(kw)
        candidates = args.pop('candidates', f.candidates)
        return restore_joint_transfer(self.path, candidates, {'x': f.x}, **args)

    def rewrite(self, edit):
        report = copy.deepcopy(self.original)
        edit(report)
        self.path.write_text(json.dumps(dict(report=report,
            sha256=hashlib.sha256(_json(report).encode()).hexdigest())), encoding='utf-8')

    def test_restores_one_plan_without_search_timing_or_compilation(self):
        f = self.f
        f.x += 4
        f.ref = f.x * 2
        before = self.path.read_bytes()
        with (patch('aks.placement_tuning._clock_ns', side_effect=AssertionError('no timing')),
              patch('aks.placement_tuning._search_transfers', side_effect=AssertionError('no search')),
              patch('aks.runtime.Compiler.__init__', side_effect=AssertionError('no compiler')),
              patch('ctypes.CDLL', side_effect=AssertionError('no library loading'))):
            result = self.restore()
        self.assertTrue(result.reused)
        self.assertIs(result.executable, f.other)
        self.assertEqual(result.report, self.original)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(f.prepare_mock.call_count, 0)
        self.assertEqual(f.other_prepare.call_count, 1)
        with patch.object(f.pool, 'zeros', side_effect=AssertionError('no replay allocation')):
            result.submit().wait(3)
        np.testing.assert_array_equal(f.out, f.ref)

    def test_subset_and_reordered_approval_match_by_identity(self):
        for candidates in ((self.f.candidates[3],), tuple(reversed(self.f.candidates))):
            with self.subTest(count=len(candidates)):
                result = self.restore(candidates=candidates)
                self.assertTrue(result.reused)
                self.assertIs(result.executable, self.f.other)
                del result

    def test_ambiguous_or_unapproved_choices_reject_before_mutation(self):
        self.f.out.fill(9)
        for candidates in (self.f.candidates[:3], (self.f.candidates[3],) * 2):
            with self.assertRaisesRegex(ValueError, 'caller-approved context match'):
                self.restore(candidates=candidates)
            np.testing.assert_array_equal(self.f.out, 9)
        self.assertEqual(self.f.other_prepare.call_count, 0)

    def test_new_buffers_new_runtime_and_relocated_binary(self):
        f = self.f
        destination = Path(self.temporary.name) / 'relocated-library'
        shutil.copyfile(f.other.library, destination)
        f.other.library = destination
        f.x, f.out = f.x.copy(), np.empty_like(f.out)
        result = self.restore(runtime=f.runtime())
        self.assertTrue(result.reused)
        self.assertIs(result.plan.inputs[0], f.x)
        self.assertIs(result.plan.outputs[0], f.out)

    def test_changed_executable_bytes_or_schedule_reject(self):
        f = self.f
        saved = f.other.library
        destination = Path(self.temporary.name) / 'different-library'
        destination.write_bytes(b'not the original binary')
        f.other.library = destination
        with self.assertRaisesRegex(ValueError, 'context match'): self.restore()
        f.other.library = saved
        f.other.metadata['schedule'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'context match'): self.restore()
        self.assertEqual(f.other_prepare.call_count, 0)

    def test_current_environment_memory_and_accuracy_must_match(self):
        for options in (dict(environment={'buffers': 'other'}), dict(rtol=1e-3),
                        dict(pool_limit=32768), dict(workspace=np.empty(16384, np.uint8)),
                        dict(workspace=None), dict(outputs=(self.f.x,))):
            with self.subTest(options=options), self.assertRaises(ValueError): self.restore(**options)
        self.assertEqual(self.f.other_prepare.call_count, 0)

    def test_current_target_and_package_context_must_match(self):
        for field, value in (('target', {}), ('package', {}), ('affinity', [-1]),
                             ('entry', 'unchecked'), ('system', 'other')):
            def edit(report):
                for context in report['contexts']: context[field] = value
            self.rewrite(edit)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'context match'):
                self.restore()
        self.assertEqual(self.f.other_prepare.call_count, 0)

    def test_current_pool_headroom_is_checked(self):
        external = self.f.pool.zeros(13 * 4096, np.uint8)
        with self.assertRaisesRegex(MemoryError, 'headroom'): self.restore()
        self.assertEqual(self.f.other_prepare.call_count, 0)
        del external
        gc.collect()
        result = self.restore()
        self.assertTrue(result.reused)

    def test_current_numerical_result_is_checked(self):
        with patch.object(self.f.other, '_call', return_value=0):
            with self.assertRaises(AssertionError): self.restore()

    def test_context_change_during_restore_rejects_returned_plan(self):
        original = self.f.other._call
        def run(*args):
            value = original(*args)
            self.f.other.metadata['changed'] = True
            return value
        with patch.object(self.f.other, '_call', side_effect=run):
            with self.assertRaisesRegex(ValueError, 'context changed'): self.restore()

    def test_checksum_duplicate_keys_and_schema_are_checked(self):
        data = json.loads(self.path.read_text())
        data['sha256'] = '0' * 64
        self.path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'checksum'): load_joint_transfer_report(self.path)
        self.path.write_text('{"report":{},"report":{},"sha256":"x"}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'duplicate'): load_joint_transfer_report(self.path)
        self.rewrite(lambda r: r.update(schema='aks-transfer-tuning-v2'))
        with self.assertRaisesRegex(ValueError, 'joint schema'): self.restore()
        self.rewrite(lambda r: None)
        with self.assertRaisesRegex(ValueError, 'schema v2'): load_transfer_report(self.path)

    def test_exclusive_save_and_detached_load(self):
        result = self.restore()
        with self.assertRaises(FileExistsError): result.save(self.path)
        data = load_joint_transfer_report(self.path)
        data['selected_index'] = -1
        self.assertEqual(load_joint_transfer_report(self.path)['selected_index'], 3)

    def test_resealed_bad_mapping_capacity_samples_and_winner_reject(self):
        edits = (lambda r: r.update(selected_index=0),
                 lambda r: r['candidates'][3].update(executable_index=0),
                 lambda r: r['candidates'][3].update(pool_bytes=1),
                 lambda r: r['candidates'][3].update(median_ns=1),
                 lambda r: r['candidates'][3]['samples_ns'].__setitem__(0, 1),
                 lambda r: r['candidates'][3]['visits'][1]['samples_ns'].__setitem__(0, 1),
                 lambda r: r['candidates'][3].update(executable_index=True),
                 lambda r: r['contexts'].append(copy.deepcopy(r['contexts'][0])),
                 lambda r: r['contexts'][1].update(workspace_bytes=-1))
        for edit in edits:
            self.rewrite(edit)
            with self.assertRaises(ValueError): self.restore()
        self.assertEqual(self.f.other_prepare.call_count, 0)

    def test_duplicate_contracts_and_mismatched_contexts_reject(self):
        self.rewrite(lambda r: r['candidates'][1].update(placement=r['candidates'][0]['placement']))
        with self.assertRaises(ValueError): self.restore()
        self.rewrite(lambda r: r['contexts'][1].update(environment={'other': 1}))
        with self.assertRaisesRegex(ValueError, 'context environment'): self.restore()

    def test_confirmation_accepted_or_reference_fallback_is_preserved(self):
        for threshold, selected in ((1.03, 3), (10, 2)):
            result = self.f.tune(policy=ConfirmationPolicy(2, min_speedup=threshold, rounds=32))
            self.original = result.report
            self.rewrite(lambda r: None)
            del result
            restored = self.restore()
            self.assertEqual(restored.report['selected_index'], selected)
            del restored
        self.rewrite(lambda r: r['confirmation']['summary'].update(accepted=True))
        with self.assertRaises(ValueError): self.restore()

    def test_budget_and_incorrect_candidates_remain_auditable(self):
        for options in (dict(max_candidates=3), dict(pool_limit=8192)):
            result = self.f.tune(**options)
            validate_joint_transfer_report(result.report)
            del result
        with patch.object(self.f.other, '_call', return_value=0):
            result = self.f.tune()
        validate_joint_transfer_report(result.report)

    def test_malformed_evidence_and_invalid_requests_are_value_errors(self):
        for report in ({}, {'schema': 'aks-joint-transfer-tuning-v1'}, [], None):
            with self.assertRaises(ValueError): validate_joint_transfer_report(report)
        for candidates in ((), (object(),)):
            with self.assertRaises(TypeError): self.restore(candidates=candidates)

    def test_pending_runtime_rejects_before_output_mutation(self):
        event, release = self.f.blocker(self.f.async_runtime)
        self.f.out.fill(5)
        try:
            with self.assertRaises(TimeoutError): self.restore()
            np.testing.assert_array_equal(self.f.out, 5)
        finally:
            release.set()
            event.wait(3)


if __name__ == '__main__': unittest.main()
