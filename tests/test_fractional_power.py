"""Constant fractional powers retain the SVE power accuracy contract."""
from dataclasses import replace
import os
from pathlib import Path
import struct
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel,Schedule,input_tensor,select
from aks.sve_fractional_pow import exponent,symbol,definitions


class FractionalPowerTests(unittest.TestCase):
    def test_constant_class_and_helper_identity(self):
        for value in (None,-.4,0,1,1.25,float('nan'),float('inf')):
            self.assertIsNone(exponent(value))
        value=exponent(.8)
        self.assertEqual(value,struct.unpack('!f',struct.pack('!f',.8))[0])
        self.assertEqual(definitions(()),'')
        self.assertEqual(definitions((value,value)),definitions((value,)))
        self.assertIn(symbol(value),definitions((value,)))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
    def test_native_accuracy_masks_special_values_and_cache(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'fractional'
        compiler=Compiler(cache_dir=root)
        rng=np.random.default_rng(932)
        n=65539
        raw=(rng.integers(1,255,n,dtype='u4')<<23)|rng.integers(0,1<<23,n,dtype='u4')
        normal=raw.view('f4')
        choices=(.16,.8,.11,.37,.4,.001,.25,.5,1-2**-24,*rng.uniform(.001,.999,8))
        special=np.array([0.,-0.,-2.,np.inf,-np.inf,np.nan,
                          np.nextafter(np.float32(0),np.float32(1))],dtype='f4')
        for c in choices:
            x=input_tensor('x',(n,))
            gate=input_tensor('gate',(n,),'i32')
            kernel=Kernel('fractional_power',select(gate>0,x**float(c),-17.))
            c32=np.float32(c)
            for backend in ('c','llvm'):
                schedule=replace(Schedule(**compiler.plan(kernel,backend=backend)['schedule']),output_layout='strided')
                new=compiler.build(kernel,backend=backend,schedule=schedule)
                reused=compiler.build(kernel,backend=backend,schedule=schedule)
                self.assertEqual(new.metadata['library_sha256'],reused.metadata['library_sha256'])
                if backend=='llvm':
                    self.assertEqual(tuple(new.metadata['metadata']['sve_pow_constants']),(float(c32),))
                output=guarded_empty((2*n,),'f4')
                output.array.fill(-678.)
                workspace=guarded_empty((new.workspace_bytes,),'u1')
                data=dict(x=normal.copy()[::-1],gate=np.ones(n,'i4'))
                call=new.prepare(**data,outputs=(output.array[::2],),workspace=workspace.array)
                reference=np.power(data['x'].astype('f8'),float(c32)).astype('f4')
                actual=call()[0]
                ulps=np.abs(actual.view('u4').astype('i8')-reference.view('u4').astype('i8'))
                self.assertLessEqual(int(ulps.max()),4,(c,backend))
                print('FRACTIONAL_DSL_ULP',float(c32),backend,int(ulps.max()),flush=True)
                for pattern in (0,1,2):
                    data['gate'][:]=0 if pattern==0 else np.arange(n)%2 if pattern==1 else 1
                    a=call()[0]
                    active=data['gate']>0
                    np.testing.assert_array_equal(a[~active],np.float32(-17))
                    ulps=np.abs(a[active].view('u4').astype('i8')-reference[active].view('u4').astype('i8'))
                    self.assertLessEqual(int(ulps.max(initial=0)),4)
                if c in (.16,.8,.37):
                    with patch('aks.sve_fractional_pow.exponent',return_value=None):
                        old=compiler.build(kernel,backend=backend,schedule=schedule)
                    data['x'][:]=np.resize(special,n)
                    wanted=old(**data)[0]
                    got=call()[0]
                    np.testing.assert_array_equal(np.isnan(got),np.isnan(wanted))
                    valid=~np.isnan(wanted)
                    np.testing.assert_array_equal(got[valid].view('u4'),wanted[valid].view('u4'))
                output.check();workspace.check()
                np.testing.assert_array_equal(output.array[1::2],np.float32(-678))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
    def test_ineligible_powers_keep_prior_source(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'unchanged')
        x=input_tensor('x',(33,))
        for c in (-.4,0.,1.,1.25,2.,input_tensor('c',(33,))):
            kernel=Kernel('power_fallback',x**c)
            for backend in ('c','llvm'):
                schedule=Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
                with patch('aks.sve_fractional_pow.exponent',return_value=None):
                    before=compiler.inspect(kernel,backend=backend,schedule=schedule)
                after=compiler.inspect(kernel,backend=backend,schedule=schedule)
                self.assertEqual(before.source_hashes,after.source_hashes)
