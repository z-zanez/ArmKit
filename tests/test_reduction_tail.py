"""Narrow independent reduction tails retain order, masks and cache fills."""
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel,Schedule,arange,for_loop,input_tensor,select


def graph(shape,loop=False):
    x=input_tensor('x',shape)
    mask=input_tensor('mask',shape)
    coordinate=arange(shape[0]).reshape(shape[0],1)
    def body(index,state,gate):
        wet=gate>0
        low=select(wet,coordinate,shape[0]).min(0,True)
        high=select(wet,coordinate,-1).max(0,True)
        value=select(wet,(state.abs()+.25)**1.25,0)
        total=value.sum(0,True,order='ordered')
        return value/(total+1)+(high-low).cast('f32')*.001
    if loop:
        steps=input_tensor('steps',(),'i32')
        output=for_loop(steps,x,body,captures=(mask,))
    else:
        output=body(None,x,mask)
    return Kernel('tail_consumer',output)


class ReductionTailTests(unittest.TestCase):
    def test_cost_geometry_and_compact_boundaries(self):
        from aks.sve_reduction_tail import count
        from aks.assertions import assertion,after
        from aks.ir import as_tensor
        driver=SimpleNamespace(lanes=16,materialized={},filling_materialized=frozenset())
        for shape,expected in (((37,33),0),((65,33),1),((65,36),0),((37,32),0),((37,40),0),((7,33),0)):
            x=input_tensor('x',shape)
            self.assertEqual(count(driver,((x**1.25).sum(0,order='ordered'),)),expected)
            self.assertEqual(count(driver,(x.sum(0),)),0)
        value=input_tensor('x',(37,33))**1.25
        driver.compact_filling={value:object()}
        self.assertEqual(count(driver,(value.sum(0),)),0)
        driver.compact_filling={}
        token=assertion(as_tensor(0,'i32'),as_tensor(True,'bool'),'tail','effect')
        self.assertEqual(count(driver,(after(token,value).sum(0),)),0)

    def test_lowering_uses_tail_and_preserves_unaffected_sources(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import ArmCEmitter,ArmLLVMEmitter
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        schedule=Schedule(matrix_engine='sve',tile=(1,16,1))
        changed=lower_sve(graph((65,33)),schedule,TARGET)
        self.assertTrue(any(i.attrs.get('horizontal_column_tail') for i in walk(changed.body)))
        for shape in ((7,33),(37,33),(37,32),(37,40),(65,36)):
            kernel=graph(shape)
            current=lower_sve(kernel,schedule,TARGET)
            with patch('aks.sve_reduction_tail.count',return_value=0):
                previous=lower_sve(kernel,schedule,TARGET)
            for emitter in (ArmCEmitter,ArmLLVMEmitter):
                self.assertEqual(emitter().emit(current),emitter().emit(previous))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeReductionTailTests(unittest.TestCase):
    def test_consumer_masks_recurrence_and_strided_guards(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'tail-scans')
        for shape in ((65,33),(65,36),(129,17)):
            for loop in (False,True):
                kernel=graph(shape,loop)
                for backend in ('c','llvm'):
                    schedule=replace(Schedule(**compiler.plan(kernel,backend=backend)['schedule']),output_layout='strided')
                    current=compiler.build(kernel,backend=backend,schedule=schedule)
                    with patch('aks.sve_reduction_tail.count',return_value=0):
                        previous=compiler.build(kernel,backend=backend,schedule=schedule)
                    changed=current.metadata['library_sha256']!=previous.metadata['library_sha256']
                    print('TAIL_TEST_CASE',shape,loop,backend,changed,flush=True)
                    if not loop and shape[1] in (33,17):
                        self.assertTrue(changed)
                    self.assertEqual(current.workspace_bytes,previous.workspace_bytes)
                    raw=np.linspace(-1,2,np.prod(shape),dtype='f4').reshape(shape)
                    gate=np.zeros(shape,'f4')
                    arrays=dict(x=raw[:,::-1],mask=gate)
                    if loop:arrays['steps']=np.array(0,'i4')
                    output=guarded_empty((shape[0],2*shape[1]),'f4')
                    scratch=guarded_empty((current.workspace_bytes,),'u1')
                    output.array.fill(-12345.)
                    call=current.prepare(**arrays,outputs=(output.array[:,::2],),workspace=scratch.array)
                    for steps in ((0,1,4) if loop else (1,)):
                        if loop:arrays['steps'][...]=steps
                        for mode in ('none','all','mixed','special'):
                            raw[:]=np.linspace(-1,2,np.prod(shape),dtype='f4').reshape(shape)
                            gate.fill(mode!='none')
                            if mode=='mixed':gate[::2,::3]=0
                            if mode=='special':
                                raw.flat[::19]=np.nan
                                raw.flat[1::19]=np.inf
                            original=raw.copy()
                            wanted=previous(**arrays)[0]
                            for _ in range(2):
                                actual=call()[0]
                                np.testing.assert_array_equal(np.isnan(actual),np.isnan(wanted))
                                valid=~np.isnan(wanted)
                                np.testing.assert_array_equal(actual[valid].view('u4'),wanted[valid].view('u4'))
                                np.testing.assert_array_equal(raw.view('u4'),original.view('u4'))
                                np.testing.assert_array_equal(output.array[:,1::2],np.float32(-12345))
                                output.check();scratch.check()
