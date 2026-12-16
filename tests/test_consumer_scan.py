"""Retain producers during independent-axis scans, including mixed reductions."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, arange, for_loop, input_tensor, select


def graph(shape, axis, loop=False):
    x = input_tensor('x', shape)
    mask = input_tensor('mask', shape)
    coordinate = arange(shape[axis]).reshape(tuple(
        shape[axis] if i == axis else 1 for i in range(len(shape))))

    def body(i, state, gate):
        wet = gate > 0
        low = select(wet, coordinate, shape[axis]).min(axis, True)
        high = select(wet, coordinate, -1).max(axis, True)
        retained = select(wet, (state.abs() + .25) ** 1.25, 0)
        total = retained.sum(axis, True, order='ordered')
        return retained / (total + 1) + (high-low).cast('f32') * .001

    if loop:
        count = input_tensor('count', (), 'i32')
        result = for_loop(count, x, body, captures=(mask,))
    else:
        result = body(None, x, mask)
    return Kernel('consumer_scan', result)


class ConsumerScanTests(unittest.TestCase):
    def test_complete_independent_scans_remove_a_traversal(self):
        from aks.arm import lower_sve
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        for shape, axis in (((7,17),0), ((2,7,33),1), ((7,2,33),0)):
            kernel = graph(shape, axis)
            schedule = Schedule(matrix_engine='sve', tile=(1,16,1))
            after = lower_sve(kernel, schedule, TARGET)
            with patch('aks.consumer_materialization.lower_consumer', return_value=None):
                before = lower_sve(kernel, schedule, TARGET)
            loops = lambda program: sum(i.op == 'for' for i in walk(program.body))
            self.assertLess(loops(after), loops(before))
            self.assertEqual(after.workspace_bytes, before.workspace_bytes)

    def test_partial_and_transposed_producers_are_not_filled(self):
        from aks.consumer_materialization import lower_consumer
        from aks.sve_reduction import SVEReductionLowerer
        from test_auto_schedule import TARGET
        p = input_tensor('x', (7,17)).exp()
        for value in (p[:3], p.T, p.reshape(17,7)):
            reduction = value.sum(0)
            kernel = Kernel('partial_scan', (reduction,p))
            driver = SVEReductionLowerer(kernel, Schedule(matrix_engine='sve',tile=(1,16,1)), TARGET)
            self.assertIsNone(lower_consumer(driver, (reduction,), (p,)))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
    def test_native_masks_recurrence_strides_and_guards(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'consumer-scan')
        for shape, axis in (((7,17),0), ((2,7,33),1), ((7,2,33),0)):
            for loop in (False,True):
                kernel = graph(shape,axis,loop)
                for backend in ('c','llvm'):
                    schedule = Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
                    self.assertEqual(schedule.matrix_engine,'sve')
                    current = compiler.build(kernel,backend=backend,schedule=schedule)
                    with patch('aks.consumer_materialization.lower_consumer',return_value=None):
                        previous = compiler.build(kernel,backend=backend,schedule=schedule)
                    self.assertNotEqual(current.metadata['library_sha256'], previous.metadata['library_sha256'])
                    self.assertEqual(current.workspace_bytes, previous.workspace_bytes)
                    backing = np.linspace(-1,2,np.prod(shape),dtype='f4').reshape(shape)
                    gate = np.zeros(shape,'f4')
                    data = dict(x=backing[...,::-1],mask=gate)
                    if loop: data['count'] = np.array(0,'i4')
                    output = guarded_empty(shape,'f4')
                    workspace = guarded_empty((current.workspace_bytes,),'u1')
                    call = current.prepare(**data,outputs=(output.array,),workspace=workspace.array)
                    for steps in ((0,1,4) if loop else (1,)):
                        if loop: data['count'][...] = steps
                        for kind in ('none','all','mixed','special'):
                            backing[:] = np.linspace(-1,2,np.prod(shape),dtype='f4').reshape(shape)
                            gate.fill(kind != 'none')
                            if kind == 'mixed': gate[...,::2] = 0
                            if kind == 'special':
                                backing.flat[::19] = np.nan
                                backing.flat[1::19] = np.inf
                            original = backing.copy()
                            wanted = previous(**data)[0]
                            for _ in range(2):
                                actual = call()[0]
                                np.testing.assert_array_equal(np.isnan(actual),np.isnan(wanted))
                                finite = ~np.isnan(wanted)
                                np.testing.assert_array_equal(actual[finite].view('u4'),wanted[finite].view('u4'))
                                np.testing.assert_array_equal(backing.view('u4'),original.view('u4'))
                                output.check()
                                workspace.check()
