import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Schedule, Target, input_tensor
from aks.active_rows import private_reads, single_column
from test_active_rows import recurrence


class SingleColumnEnvelopeTests(unittest.TestCase):
    def test_private_reads_require_disjoint_completed_storage(self):
        x = input_tensor('x',(36,1))
        destination = input_tensor('out',x.shape)
        source = x + 1
        driver = SimpleNamespace(materialized={x:(0,'f32'),destination:(1024,'f32')},
            workspace_rotations={},filling_materialized=set(),row_cache_values={})
        self.assertEqual(private_reads(driver,source,destination),(x,))
        driver.materialized[x] = (1024,'f32')
        self.assertIsNone(private_reads(driver,source,destination))
        driver.materialized[x] = (0,'f32')
        phase = object()
        driver.workspace_rotations = {0:(1024,phase),1024:(0,phase)}
        self.assertEqual(private_reads(driver,source,destination),(x,))
        driver.workspace_rotations[0] = (1024,object())
        self.assertIsNone(private_reads(driver,source,destination))
        driver.workspace_rotations = {}
        driver.filling_materialized.add(x)
        self.assertIsNone(private_reads(driver,source,destination))
        driver.filling_materialized.clear()
        driver.row_cache_values[x] = (0,True)
        self.assertIsNone(private_reads(driver,source,destination))

    def test_wide_lowering_is_unchanged(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        from aks.active_rows import plan
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(1, 64, 1))
        for shape in ((36, 16), (36, 17), (36, 32), (36, 33), (8, 1)):
            kernel = recurrence(*shape, True)
            current = lower_sve(kernel, schedule, target)
            def preceding(driver, source, destination):
                return None if source.shape[1:] == (1,) else plan(driver, source, destination)
            with patch('aks.active_rows.plan', side_effect=preceding):
                old = lower_sve(kernel, schedule, target)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(current), emitter().emit(old))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeSingleColumnEnvelopeTests(unittest.TestCase):
    def test_limits_snapshots_layouts_and_replay(self):
        from aks.active_rows import plan
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'single-column')
        hits = []
        for height in (17, 36, 65):
            for nested in (False, True):
                kernel = recurrence(height, 1, nested)
                for backend in ('c', 'llvm'):
                    schedule = replace(Schedule(**compiler.plan(kernel, backend=backend)['schedule']),
                                       output_layout='strided')
                    with patch('aks.active_rows.single_column', wraps=single_column) as selected:
                        new = compiler.build(kernel, backend=backend, schedule=schedule)
                        hits.append(selected.call_count)
                    def preceding(driver, source, destination):
                        return None if source.shape[1:] == (1,) else plan(driver, source, destination)
                    with patch('aks.active_rows.plan', side_effect=preceding):
                        old = compiler.build(kernel, backend=backend, schedule=schedule)
                    raw = np.linspace(-.5, 1, height, dtype='f4').reshape(height, 1)
                    owners = dict(x=guarded_copy(raw[::-1]),
                        rho=guarded_copy(np.full((height,1),2.,'f4')),
                        low=guarded_copy(np.array([0],'i4')), high=guarded_copy(np.array([0],'i4')),
                        steps=guarded_copy(np.array(0,'i4')))
                    inputs = {name: owner.array for name, owner in owners.items()}
                    out = guarded_empty((height,2),'f4')
                    out.array.fill(123)
                    scratch = guarded_empty((new.workspace_bytes,),'u1')
                    call = new.prepare(**inputs, outputs=(out.array[:, :1],), workspace=scratch.array)
                    for lo, hi in ((2,4),(0,height-1),(height,height+1),(-4,-1),(6,1),
                                   (-2**31,2**31-1),(2**31-1,-2**31),(height-2,height-1)):
                        inputs['low'].fill(lo)
                        inputs['high'].fill(hi)
                        for count in (0,1,3,2):
                            inputs['steps'][...] = count
                            wanted, = old(**inputs)
                            actual, = call()
                            np.testing.assert_array_equal(actual.copy().view('u4'),wanted.copy().view('u4'))
                            np.testing.assert_array_equal(out.array[:,1],123)
                            for owner in (*owners.values(),out,scratch):
                                owner.check()
                    inputs['x'].flat[:5] = [0.,-0.,np.inf,-np.inf,np.nan]
                    inputs['low'].fill(0)
                    inputs['high'].fill(height-1)
                    wanted, = old(**inputs)
                    actual, = call()
                    np.testing.assert_array_equal(np.isnan(actual), np.isnan(wanted))
                    finite = ~np.isnan(wanted)
                    np.testing.assert_array_equal(actual[finite].view('u4'),wanted[finite].view('u4'))
        self.assertTrue(all(hits), hits)


if __name__ == '__main__':
    unittest.main()
