"""Partial FP64 halves preserve active power values and lane mapping."""
import os
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor, select


def patterns(lanes):
    index = np.arange(lanes)
    return dict(empty=index<0, singleton=index==lanes-1,
                low_pair=index<2, high_pair=index>=lanes-2,
                low=index<lanes//2, high=index>=lanes//2,
                split=(index==0)|(index==lanes-1),
                alternating=index%2==0, dense=index>=0)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativePowerHalvesTests(unittest.TestCase):
    def test_masks_halves_tails_special_values_and_replay(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'halves')
        target=Target.host()
        lanes=target.sve_bits//32
        size=lanes*2048+1
        x,y,mask=(input_tensor(name,(size,)) for name in ('x','y','mask'))
        kernel=Kernel('half_power',select(mask>0,x**y,-17.))
        rng=np.random.default_rng(47162)
        arrays=dict(x=np.exp2(rng.uniform(-149,127,size)).astype('f4')[::-1],
                    y=rng.uniform(-4,4,size).astype('f4')[::-1],mask=np.zeros(size,'f4'))
        special=np.array([0.,-0.,-2.,-1.,-.5,.5,1.,2.,np.inf,-np.inf,np.nan,
                          np.nextafter(np.float32(0),np.float32(1))],'f4')
        sx,sy=np.meshgrid(special,special)
        arrays['x'][:len(sx.ravel())*lanes]=np.repeat(sx.ravel(),lanes)
        arrays['y'][:len(sy.ravel())*lanes]=np.repeat(sy.ravel(),lanes)
        with np.errstate(all='ignore'):
            reference=np.power(arrays['x'].astype('f8'),arrays['y'].astype('f8')).astype('f4')
        for backend in ('c','llvm'):
            schedule=replace(Schedule(**compiler.plan(kernel,backend=backend,target=target)['schedule']),
                             output_layout='strided')
            current=compiler.build(kernel,backend=backend,schedule=schedule,target=target)
            output=guarded_empty((size*2,),'f4')
            output.array.fill(-12345.)
            scratch=guarded_empty((current.workspace_bytes,),'u1')
            call=current.prepare(**arrays,outputs=(output.array[::2],),workspace=scratch.array)
            maximum=0
            for label,pattern in patterns(lanes).items():
                arrays['mask'][:]=np.resize(pattern,size)
                accurate=np.where(arrays['mask']>0,reference,np.float32(-17))
                for _ in range(2):
                    actual=call()[0]
                    np.testing.assert_array_equal(np.isnan(actual),np.isnan(accurate))
                    np.testing.assert_array_equal(np.isinf(actual),np.isinf(accurate))
                    known=~np.isnan(accurate)
                    np.testing.assert_array_equal(np.signbit(actual[known]),np.signbit(accurate[known]))
                    finite=np.isfinite(accurate)
                    ulps=np.abs(actual[finite].view('u4').astype('i8')-accurate[finite].view('u4').astype('i8'))
                    maximum=max(maximum,int(ulps.max(initial=0)))
                    self.assertLessEqual(maximum,4,(backend,label))
                    np.testing.assert_array_equal(output.array[1::2],np.float32(-12345))
                    output.check();scratch.check()
            print('POWER_HALVES_ULP',backend,maximum,flush=True)
