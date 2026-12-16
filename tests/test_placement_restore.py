import gc
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import ConfirmationPolicy, Kernel, input_tensor, load_transfer_report, restore_transfer
from aks.placement_policy import validate_transfer_report
from aks.tuning import _json
import test_placement_tuning as placement_tests


class PlacementRestoreTests(unittest.TestCase):
    def setUp(self):
        self.f = placement_tests.PlacementTuningTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / 'placement.json'
        self.original = self.f.tune()
        self.original.save(self.path)
        self.f.prepare_mock.reset_mock()

    def restore(self, **kw):
        f = self.f
        args = dict(runtime=f.async_runtime, memory_pool=f.pool, outputs=(f.out,),
                    workspace=f.scratch, reference=(f.ref,), rtol=0, atol=0,
                    environment={'buffers': 'test-mocked'})
        args.update(kw)
        return restore_transfer(self.path, f.exe, {'x': f.x}, **args)

    def rewrite(self, edit):
        report = self.original.report
        edit(report)
        # Deliberately reseal corrupt evidence: semantic validation must still fail.
        self.path.write_text(json.dumps(dict(report=report,
            sha256=hashlib.sha256(_json(report).encode()).hexdigest())), encoding='utf-8')

    def test_save_load_and_restore_only_one_plan_without_search(self):
        f = self.f
        f.x += 3
        f.ref = f.x * 2
        before = self.path.read_bytes()
        with (patch('aks.placement_tuning._clock_ns', side_effect=AssertionError('no timing')),
              patch('aks.placement_tuning.tune_transfer', side_effect=AssertionError('no search')),
              patch('aks.runtime.Compiler.__init__', side_effect=AssertionError('no compilation'))):
            result = self.restore()
        self.assertTrue(result.reused)
        self.assertFalse(self.original.reused)
        self.assertEqual(result.report, load_transfer_report(self.path))
        self.assertEqual(result.report, self.original.report)
        self.assertEqual(f.prepare_mock.call_count, 1)
        self.assertEqual(before, self.path.read_bytes())
        with patch.object(f.pool, 'zeros', side_effect=AssertionError('no tensor allocation')):
            result.submit().wait(3)
        np.testing.assert_array_equal(f.out, f.ref)

    def test_exclusive_save_and_detached_load(self):
        with self.assertRaises(FileExistsError): self.original.save(self.path)
        loaded = load_transfer_report(self.path)
        loaded['selected_index'] = -1
        self.assertEqual(load_transfer_report(self.path)['selected_index'], 1)

    def test_ignores_report_paths_never_loads_arbitrary_code(self):
        self.rewrite(lambda r: [b.__setitem__('path', '/not/a/library/do-not-load.so') for b in r['binaries']])
        with patch('ctypes.CDLL', side_effect=AssertionError('must use caller executable')):
            result = self.restore()
        self.assertTrue(result.reused)

    def test_library_location_and_new_runtime_thread_ids_can_change(self):
        destination = Path(self.temporary.name) / 'relocated-library'
        shutil.copyfile(self.f.exe.library, destination)
        self.f.exe.library = destination
        runtime = self.f.runtime()
        self.assertNotEqual(runtime.workers['copy']['tid'], self.f.async_runtime.workers['copy']['tid'])
        result = self.restore(runtime=runtime)
        self.assertTrue(result.reused)

    def test_unchanged_buffers_can_be_rebound_at_new_addresses(self):
        f = self.f
        f.x = f.x.copy()
        f.out = np.empty_like(f.x)
        result = self.restore()
        self.assertIs(result.plan.inputs[0], f.x)
        self.assertIs(result.plan.outputs[0], f.out)

    def test_context_changes_fail_before_preparing(self):
        for field, value in (('package', {}), ('target', {}), ('affinity', [-1]),
                             ('service_cpus', {'copy': 2, 'compute': 3}), ('parallel_plan', {}),
                             ('entry', 'unchecked'), ('workspace_bytes', 4)):
            with self.subTest(field=field):
                def edit(report):
                    report['context'][field] = value
                    if field == 'service_cpus':
                        for lane, cpu in value.items(): report['workers'][lane]['cpu'] = cpu
                self.rewrite(edit)
                with self.assertRaises(ValueError): self.restore()
        self.assertEqual(self.f.prepare_mock.call_count, 0)

    def test_environment_accuracy_budget_and_approval_changes_fail(self):
        for kw in (dict(environment={'buffers': 'other'}), dict(rtol=1), dict(atol=True),
                   dict(pool_limit=4096), dict(placements=(self.f.direct,)),
                   dict(workspace=np.empty(4, np.uint8)), dict(workspace=None)):
            with self.subTest(kw=kw), self.assertRaises(ValueError): self.restore(**kw)
        self.assertEqual(self.f.prepare_mock.call_count, 0)

    def test_binary_content_change_fails_before_preparing(self):
        destination = Path(self.temporary.name) / 'different-library'
        destination.write_bytes(b'not the saved executable')
        self.f.exe.library = destination
        with self.assertRaisesRegex(ValueError, 'context mismatch'): self.restore()
        self.assertEqual(self.f.prepare_mock.call_count, 0)

    def test_report_checksum_and_duplicate_keys_are_rejected(self):
        data = json.loads(self.path.read_text())
        data['sha256'] = '0' * 64
        self.path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'checksum'): load_transfer_report(self.path)
        self.path.write_text('{"report":{},"report":{},"sha256":"x"}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'duplicate'): load_transfer_report(self.path)

    def test_resealed_bad_selection_statistics_and_capacity_are_rejected(self):
        edits = [lambda r: r.__setitem__('selected_index', 0),
                 lambda r: r.__setitem__('ranked_indices', [1]),
                 lambda r: r['candidates'][1].__setitem__('median_ns', 1),
                 lambda r: r['candidates'][1].__setitem__('pool_bytes', 1),
                 lambda r: r['candidates'][1]['samples_ns'].__setitem__(0, True),
                 lambda r: r['candidates'][1]['visits'][1]['samples_ns'].__setitem__(0, 3),
                 lambda r: r['candidates'][1].__setitem__('status', 'incorrect')]
        for edit in edits:
            self.rewrite(edit)
            with self.assertRaises(ValueError): self.restore()
        self.assertEqual(self.f.prepare_mock.call_count, 0)

    def test_legacy_report_does_not_silently_get_a_new_context(self):
        self.rewrite(lambda r: r.__setitem__('schema', 'aks-transfer-tuning-v1'))
        with self.assertRaisesRegex(ValueError, 'schema v2'): self.restore()

    def test_current_correctness_is_required(self):
        with self.assertRaises(AssertionError): self.restore(reference=(self.f.ref + 1,))
        self.assertEqual(self.f.prepare_mock.call_count, 1)

    def test_current_pool_headroom_still_enforced(self):
        external = self.f.pool.zeros(57344, np.uint8)
        with self.assertRaises(MemoryError): self.restore()
        self.assertEqual(self.f.prepare_mock.call_count, 0)
        del external
        gc.collect()
        self.assertTrue(self.restore().reused)

    def test_confirmation_report_is_recomputed(self):
        result = self.f.tune(policy=ConfirmationPolicy(0, rounds=32))
        report = result.report
        self.assertEqual(validate_transfer_report(report), report)
        report['confirmation']['summary']['accepted'] = False
        with self.assertRaisesRegex(ValueError, 'confirmation summary'): validate_transfer_report(report)
        report = result.report
        report['confirmation']['visits'][0]['role'] = 'candidate'
        with self.assertRaisesRegex(ValueError, 'confirmation order'): validate_transfer_report(report)

    def test_failed_confirmation_can_restore_valid_reference(self):
        self.f.costs[self.f.staged] = 198
        result = self.f.tune(policy=ConfirmationPolicy(0, rounds=32))
        self.assertEqual(result.placement, self.f.direct)
        self.assertEqual(validate_transfer_report(result.report), result.report)
        self.original = result
        self.rewrite(lambda r: None)
        self.assertEqual(self.restore().placement, self.f.direct)

    def test_small_budget_report_with_skips_is_restorable(self):
        self.original = self.f.tune(pool_limit=0)
        self.rewrite(lambda r: None)
        result = self.restore(pool_limit=0)
        self.assertEqual(result.placement, self.f.direct)

    def test_malformed_evidence_is_value_error(self):
        for report in (None, [], {}, dict(schema='aks-transfer-tuning-v2')):
            with self.assertRaises(ValueError): validate_transfer_report(report)

    def test_partial_rounds_and_incomplete_confirmation_validate(self):
        self.f.prepared.clear()
        with patch('aks.placement_tuning._clock', side_effect=lambda: 1000 if len(self.f.prepared) >= 7 else 0):
            result = self.f.tune(max_seconds=10)
        self.assertEqual(validate_transfer_report(result.report), result.report)
        self.f.prepared.clear()
        with patch('aks.placement_tuning._clock', side_effect=lambda: 1000 if len(self.f.prepared) >= 7 else 0):
            result = self.f.tune(rounds=2, max_seconds=10, policy=ConfirmationPolicy(0, rounds=32))
        self.assertEqual(validate_transfer_report(result.report), result.report)

    def test_input_output_and_workspace_aliases_fail_before_restore(self):
        for kw in (dict(outputs=(self.f.x,)), dict(workspace=self.f.x), dict(reference=(self.f.out,))):
            with self.subTest(kw=kw), self.assertRaises(ValueError): self.restore(**kw)
        self.assertEqual(self.f.prepare_mock.call_count, 0)

    def test_scalar_key_values_are_preserved_without_data_hashing_all_inputs(self):
        f = self.f
        f.exe.kernel = Kernel('scalar_placement', input_tensor('x', ()) * 2)
        f.x, f.out = np.array(3, np.float32), np.empty((), np.float32)
        f.ref = np.array(f.x * 2, np.float32)
        def call(inputs, outputs, strides, workspace):
            value = ctypes.cast(inputs[0], ctypes.POINTER(ctypes.c_float))[0]
            ctypes.cast(outputs[0], ctypes.POINTER(ctypes.c_float))[0] = value * 2
            return 0
        f.exe._call = call
        self.original = f.tune(key_inputs=('x',))
        self.rewrite(lambda r: None)
        self.assertTrue(self.restore(key_inputs=('x',)).reused)
        f.x[...] = 4
        f.ref = np.array(f.x * 2, np.float32)
        with self.assertRaisesRegex(ValueError, 'context mismatch'): self.restore(key_inputs=('x',))

    def test_changed_context_during_restore_does_not_return_a_plan(self):
        import aks.placement_policy as module
        original = module.placement_context
        calls = 0
        def context(*args, **kwargs):
            nonlocal calls
            value = original(*args, **kwargs)
            calls += 1
            if calls == 2: value['target'] = {}
            return value
        with patch.object(module, 'placement_context', side_effect=context):
            with self.assertRaisesRegex(ValueError, 'changed during'): self.restore()


if __name__ == '__main__': unittest.main()
