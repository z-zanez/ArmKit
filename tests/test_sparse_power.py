"""Singleton active lanes retain the public power accuracy and mask contract."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor, select


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeSparsePowerTests(unittest.TestCase):
    def test_singletons_at_every_lane_random_values_and_specials(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])
        compiler = Compiler(cache_dir=root/'sparse-power')
        target = Target.host()
        lanes = target.sve_bits//32
        size = lanes*4096+1
        x,y,mask = (input_tensor(name,(size,)) for name in ('x','y','mask'))
        kernel = Kernel('singleton_power',select(mask>0,x**y,-17.))
        rng = np.random.default_rng(41123)
        bases = np.exp2(rng.uniform(-149,127,size)).astype('f4')
        powers = rng.uniform(-4,4,size).astype('f4')
        special = np.array([0.,-0.,-2.,-1.,-.5,.5,1.,2.,np.inf,-np.inf,np.nan,
                            np.nextafter(np.float32(0),np.float32(1))],'f4')
        sx,sy = np.meshgrid(special,special)
        for start in range(0,lanes*len(sx.ravel()),lanes):
            bases[start:start+lanes] = sx.ravel()[start//lanes]
            powers[start:start+lanes] = sy.ravel()[start//lanes]
        # Views retain reversed physical strides while moving the active lane.
        arrays = dict(x=bases[::-1],y=powers[::-1],mask=np.zeros(size,'f4'))
        snapshots = {k:v.copy() for k,v in arrays.items() if k!='mask'}
        with np.errstate(all='ignore'):
            reference = np.power(arrays['x'].astype('f8'),arrays['y'].astype('f8')).astype('f4')
        for backend in ('c','llvm'):
            schedule = Schedule(**compiler.plan(kernel,backend=backend,target=target)['schedule'])
            self.assertEqual(schedule.matrix_engine,'sve')
            executable = compiler.build(kernel,backend=backend,schedule=schedule,target=target)
            output = guarded_empty((size,),'f4')
            scratch = guarded_empty((executable.workspace_bytes,),'u1')
            call = executable.prepare(**arrays,outputs=(output.array,),workspace=scratch.array)
            maximum = 0
            for lane in range(-1,lanes):
                arrays['mask'].fill(0)
                if lane>=0: arrays['mask'][lane::lanes]=1
                wanted = np.where(arrays['mask']>0,reference,np.float32(-17))
                for _ in range(2):
                    actual = call()[0]
                    np.testing.assert_array_equal(np.isnan(actual),np.isnan(wanted))
                    np.testing.assert_array_equal(np.isinf(actual),np.isinf(wanted))
                    known = ~np.isnan(wanted)
                    np.testing.assert_array_equal(np.signbit(actual[known]),np.signbit(wanted[known]))
                    finite = np.isfinite(wanted)
                    ulp = np.abs(actual[finite].view('u4').astype('i8')-wanted[finite].view('u4').astype('i8'))
                    maximum = max(maximum,int(ulp.max(initial=0)))
                    self.assertLessEqual(maximum,4)
                    output.check(); scratch.check()
                    for name,original in snapshots.items():
                        np.testing.assert_array_equal(arrays[name].view('u4'),original.view('u4'))
            print('SPARSE_POWER_MAX_ULP',backend,maximum,flush=True)
