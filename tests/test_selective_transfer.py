import gc
import itertools
import threading
import unittest
import weakref
from unittest.mock import patch

import numpy as np

from aks import AsyncExecutionError, TransferPlacement
import test_transfer as transfer_tests


class SelectiveTransferTests(unittest.TestCase):
    setUp = transfer_tests.TransferTests.setUp
    runtime = transfer_tests.TransferTests.runtime
    blocker = transfer_tests.TransferTests.blocker
    executable = transfer_tests.TransferTests.executable

    def test_all_combinations_refresh_and_direct_buffers(self):
        executable = self.executable(outputs=2)
        source = np.arange(8, dtype=np.float32)
        runtime = self.runtime()
        for inp, out0, out1, scratch in itertools.product((False, True), repeat=4):
            with self.subTest(input=inp, outputs=(out0, out1), scratch=scratch):
                output = (np.zeros_like(source), np.zeros_like(source))
                indices = tuple(i for i, yes in enumerate((out0, out1)) if yes)
                placement = TransferPlacement(('x',) if inp else (), indices, 'pool' if scratch else 'caller')
                workspace = None if scratch else np.empty(0, np.uint8)
                plan = executable.prepare_transfer(self.pool, x=source, outputs=output,
                    placement=placement, workspace=workspace)
                self.assertEqual(plan.placement, placement)
                self.assertEqual(plan.operation_count, 1 + inp + out0 + out1)
                self.assertEqual(plan.copy_bytes, source.nbytes * (inp + out0 + out1))
                self.assertEqual(plan._call.inputs[0] is source, not inp)
                for index, staged in enumerate((out0, out1)):
                    self.assertEqual(plan._call.outputs[index] is output[index], not staged)
                if not scratch: self.assertIs(plan._call.workspace, workspace)
                for repeat in range(2):
                    source += 1
                    run = runtime.submit_transfer(plan)
                    run.wait(3)
                    self.assertEqual(len(run.events), plan.operation_count)
                    self.assertEqual(sum(row.get('bytes', 0) for row in run.records), plan.copy_bytes)
                    for index in range(2): np.testing.assert_array_equal(output[index], source * (index + 2))

    def test_frozen_selection_and_invalid_contracts(self):
        for kwargs in (dict(inputs=['x']), dict(inputs=('x', 'x')), dict(inputs=('',)),
                       dict(outputs=[0]), dict(outputs=(True,)), dict(outputs=(-1,)),
                       dict(outputs=(0, 0)), dict(workspace='HBM')):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): TransferPlacement(**kwargs)
        with self.assertRaises(AttributeError): TransferPlacement().inputs = ()
        executable = self.executable()
        source = np.ones(8, np.float32)
        with patch.object(self.pool, 'zeros', side_effect=AssertionError('must validate before allocation')):
            for placement in (TransferPlacement(inputs=('missing',)), TransferPlacement(outputs=(1,)),
                              TransferPlacement(workspace='caller')):
                with self.assertRaises(ValueError): executable.prepare_transfer(self.pool, x=source, placement=placement)
            with self.assertRaises(TypeError): executable.prepare_transfer(self.pool, x=source, placement={})
            with self.assertRaises(ValueError): executable.prepare_transfer(self.pool, x=source, workspace=np.empty(0))

    def test_direct_plan_allocates_nothing_and_uses_one_queue_slot(self):
        source, output = np.ones(8, np.float32), np.zeros(8, np.float32)
        executable = self.executable()
        with patch.object(self.pool, 'zeros', side_effect=AssertionError('unexpected staging allocation')):
            plan = executable.prepare_transfer(self.pool, x=source, outputs=(output,),
                placement=TransferPlacement((), (), 'caller'), workspace=np.empty(0, np.uint8))
        self.runtime(max_pending=1).submit_transfer(plan).wait(3)
        np.testing.assert_array_equal(output, 2)

    def test_caller_workspace_checks_and_retention(self):
        executable = self.executable()
        executable.workspace_bytes = 32
        source = np.ones(8, np.float32)
        placement = TransferPlacement((), (), 'caller')
        for workspace in (np.empty(31, np.uint8), source, np.empty(64, np.uint8)[::2]):
            with self.assertRaises(ValueError):
                executable.prepare_transfer(self.pool, x=source, placement=placement, workspace=workspace)
        workspace = np.empty(32, np.uint8)
        plan = executable.prepare_transfer(self.pool, x=source, placement=placement, workspace=workspace)
        ref = weakref.ref(workspace)
        del workspace
        self.assertIsNotNone(ref())
        plan._call.workspace.shape = (4, 8)
        with self.assertRaisesRegex(ValueError, 'metadata'): self.runtime().submit_transfer(plan)

    def test_direct_output_orders_dependent_group_before_upload(self):
        source = np.arange(8, dtype=np.float32)
        middle, output = np.empty_like(source), np.empty_like(source)
        first = self.executable().prepare_transfer(self.pool, x=source, outputs=(middle,),
                                                   placement=TransferPlacement(outputs=()))
        second = self.executable().prepare_transfer(self.pool, x=middle, outputs=(output,))
        run = self.runtime().submit_transfers((first, second), pipeline=True)
        run.wait(3)
        self.assertFalse(run.pipelined)
        np.testing.assert_array_equal(output, source * 4)
        compute = next(row for row in run.records if (row['group'], row['role']) == (0, 'compute'))
        upload = next(row for row in run.records if (row['group'], row['role']) == (1, 'input:0'))
        self.assertIn(compute['index'], upload['dependencies'])
        self.assertLessEqual(compute['finished_ns'], upload['started_ns'])

    def test_empty_direct_output_preserves_explicit_serial_order(self):
        plans = [self.executable(0).prepare_transfer(self.pool, x=np.empty(0, np.float32),
                  placement=TransferPlacement((), ())) for _ in range(2)]
        run = self.runtime().submit_transfers(plans)
        run.wait(3)
        first, second = run.records
        self.assertIn(first['index'], second['dependencies'])

    def test_independent_selective_prefetch_can_overlap_compute(self):
        first_executable = self.executable()
        entered, release = threading.Event(), threading.Event()
        original = first_executable._call
        def call(*args):
            entered.set()
            if not release.wait(5): raise RuntimeError('test timeout')
            return original(*args)
        first_executable._call = call
        self.addCleanup(release.set)
        first = first_executable.prepare_transfer(self.pool, x=np.ones(8, np.float32),
                                                 placement=TransferPlacement((), ()))
        second = self.executable().prepare_transfer(self.pool, x=np.ones(8, np.float32))
        run = self.runtime().submit_transfers((first, second), pipeline=True)
        self.assertTrue(entered.wait(3))
        self.assertTrue(run.pipelined)
        run.events[1].wait(3)
        self.assertFalse(run.events[0].done)
        release.set()
        run.wait(3)

    def test_all_inplace_placements_refresh_without_self_copy(self):
        for inp, out in itertools.product((False, True), repeat=2):
            source = np.arange(8, dtype=np.float32)
            reference = source.copy()
            plan = self.executable().prepare_transfer(self.pool, x=source, outputs=(source,),
                placement=TransferPlacement(('x',) if inp else (), (0,) if out else ()))
            runtime = self.runtime()
            for repeat in range(2):
                runtime.submit_transfer(plan).wait(3)
                reference *= 2
                np.testing.assert_array_equal(source, reference)

    def test_direct_input_is_ordered_after_prior_runtime_copy(self):
        source, external = np.arange(8, dtype=np.float32), np.zeros(8, np.float32)
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        copied = runtime.copy(source, external, after=(gate,))
        plan = self.executable().prepare_transfer(self.pool, x=external, placement=TransferPlacement(inputs=()))
        run = runtime.submit_transfer(plan)
        compute = run.records[0]
        self.assertIn(copied.record['index'], compute['dependencies'])
        release.set()
        run.wait(3)
        np.testing.assert_array_equal(plan.outputs[0], source * 2)

    def test_direct_ownership_and_cancel_before_compute(self):
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        source, output = np.ones(8, np.float32), np.full(8, -1, np.float32)
        plan = self.executable().prepare_transfer(self.pool, x=source, outputs=(output,),
                                                  placement=TransferPlacement((), ()))
        refs = [weakref.ref(a) for a in (source, output)]
        run = runtime.submit_transfer(plan, after=(gate,))
        del plan, source, output
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in refs))
        self.assertEqual(run.cancel(), 1)
        release.set()
        with self.assertRaises(AsyncExecutionError): run.wait(3)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))


if __name__ == '__main__':
    unittest.main()
