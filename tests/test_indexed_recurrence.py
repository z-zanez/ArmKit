"""Exact row recurrences from ordinary loops, not application-specific scans."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, arange, for_loop, gather, input_tensor, scatter
from aks.sve_indexed_recurrence import plan

def graph(rows=7,width=33,*,masked=False,offset=0,transpose=False,observer=False,
          lane_start=0,lane_step=1,read_masked=False,overflow=False,capture_rows=None):
    x=input_tensor('x',(rows,width))
    a=input_tensor('a',(rows if capture_rows is None else capture_rows,width))
    b=input_tensor('b',(rows,width))
    def body(step,state,a):
        lane=arange(lane_start,lane_start+width*lane_step,lane_step)
        if overflow:lane=(lane+2147483647)-2147483647
        at=(step+1)*width+lane
        prior=at-width+offset
        value=(gather(state,prior,mask=arange(width)<width-1 if read_masked else None)-gather(a,prior))*.75
        return scatter(state,at,value,mask=arange(width)<width-1 if masked else None)
    result=for_loop(rows-1,x.reshape(rows*width),body,captures=(a.reshape(rows*width),)).reshape((rows,width))
    output=result-b
    if transpose:output=output.transpose(1,0)
    return Kernel('ordered_rows',(output,result*1.25) if observer else output)

class RecurrenceProofTests(unittest.TestCase):
    def test_unresolved_capture_dimension_falls_back(self):
        self.assertIsNone(plan(graph(capture_rows='levels')))

    def test_selection_and_rejections(self):
        self.assertIsNotNone(plan(graph()))
        self.assertIsNotNone(plan(graph(observer=True)))
        for kwargs in ({'masked':True},{'offset':1},{'transpose':True},{'rows':1},
                       {'lane_start':1},{'lane_step':-1},{'read_masked':True},{'overflow':True}):
            self.assertIsNone(plan(graph(**kwargs)))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeRecurrenceTests(unittest.TestCase):
    def test_declined_programs_keep_previous_source(self):
        from unittest.mock import patch
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'declined')
        for kwargs in ({'masked':True},{'offset':1},{'transpose':True},{'rows':1}):
            kernel=graph(**kwargs)
            for backend in ('c','llvm'):
                planned=compiler.plan(kernel,backend=backend,target=Target.host())
                schedule=Schedule(**planned['schedule'])
                with patch('aks.sve_indexed_recurrence.lower',return_value=None):
                    previous=compiler.build(kernel,backend=backend,schedule=schedule)
                current=compiler.build(kernel,backend=backend,schedule=schedule)
                suffix='.c' if backend=='c' else '.ll'
                self.assertEqual(Path(previous.library).with_suffix(suffix).read_bytes(),
                                 Path(current.library).with_suffix(suffix).read_bytes())

    def test_special_values_and_cancellation(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'special')
        kernel=graph(9,19,observer=True)
        x=np.resize(np.array([0.,-0.,1e20,-1e20,np.inf,-np.inf,np.nan,1e-30],dtype='f4'),(9,19))
        a=np.resize(np.array([1.,-1.,0.,-0.,1e20,-1e20,1e-30],dtype='f4'),(9,19))
        b=np.zeros_like(x)
        with np.errstate(all='ignore'):expected=kernel.interpret(x=x,a=a,b=b)
        for backend in ('c','llvm'):
            planned=compiler.plan(kernel,backend=backend,target=Target.host())
            exe=compiler.build(kernel,backend=backend,schedule=Schedule(**planned['schedule']))
            self.assertEqual(exe.workspace_bytes,0)
            call=exe.prepare(x=x,a=a,b=b);call()
            for got,want in zip(call.outputs,expected):
                np.testing.assert_array_equal(np.isnan(got),np.isnan(want))
                finite=~np.isnan(want)
                np.testing.assert_array_equal(got[finite].view('u4'),want[finite].view('u4'))

    def test_exact_order_layouts_and_multiple_consumers(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'recurrences')
        for rows,width in ((2,1),(7,19),(36,33)):
            kernel=graph(rows,width,observer=True)
            rng=np.random.default_rng(71)
            values={name:rng.normal(size=(rows,width)).astype('f4') for name in ('x','a','b')}
            for backend in ('c','llvm'):
                planned=compiler.plan(kernel,backend=backend,target=Target.host())
                exe=compiler.build(kernel,backend=backend,schedule=Schedule(**{**planned['schedule'],'output_layout':'strided'}))
                self.assertEqual(exe.workspace_bytes,0)
                for layout in ('plain','reverse','transpose'):
                    inputs={name:(v if layout=='plain' else v[:,::-1] if layout=='reverse' else np.ascontiguousarray(v.T).T)
                            for name,v in values.items()}
                    expected=kernel.interpret(**inputs)
                    before={n:v.copy() for n,v in inputs.items()}
                    for mode in ('plain','reverse','transpose','padded'):
                        storage=[destination(w.shape,'f4',mode) for w in expected]
                        call=exe.prepare(**inputs,outputs=[s[1] for s in storage])
                        for _ in range(2):
                            call()
                            for (raw,out,touched),want in zip(storage,expected):
                                np.testing.assert_array_equal(out.view('u4'),want.view('u4'))
                                np.testing.assert_array_equal(raw[~touched],93)
                            for n,v in inputs.items():np.testing.assert_array_equal(v.view('u4'),before[n].view('u4'))
