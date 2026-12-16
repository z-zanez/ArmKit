"""Simultaneous row states, shared intermediates, and independent row exports."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel,Schedule,Target,arange,for_loop,gather,input_tensor,scatter
from aks.sve_indexed_recurrence import plan

def graph(rows=7,width=19,count=2,*,masked=False,shift=False,subset=False,producer=True,invariant=False,changing_capture=False):
    states=tuple(input_tensor(f'x{i}',(rows,width)) for i in range(count))
    a=input_tensor('a',(rows-1,width))
    coefficient=(a*a+1.).sqrt()
    if invariant:
        bias=input_tensor('bias',(width,))
        scale=(.5*(1.+bias*bias)/(2.+bias*bias)).sqrt()
        coefficient=coefficient*((scale*scale).reshape((1,width)))
    def body(step,*args):
        current,source=args[:-1],args[-1]
        if changing_capture:
            source=(source+step.cast('f32')).reshape((rows-1)*width)
        at=(step+1)*width+arange(width)
        previous=at-width
        old=tuple(gather(state,previous) for state in current)
        term=gather(source,previous)
        updated=[old[i]*.75+old[(i+1)%count]*.125+term*.01 for i in range(count)]
        if count>1:updated[1]=old[1]*.75+updated[0]*.125
        return tuple(scatter(state,at+(1 if shift and i==0 else 0),value,
                     mask=arange(width)<width-1 if masked and i==0 else None)
                     for i,(state,value) in enumerate(zip(current,updated)))
    result=for_loop(rows-1,tuple(n.reshape(rows*width) for n in states),body,
                    captures=(coefficient if changing_capture else coefficient.reshape((rows-1)*width),))
    result=tuple(n.reshape((rows,width)) for n in result)
    selected=result[-1:] if subset else result
    return Kernel('coupled_rows',((coefficient,) if producer else ())+selected)

class CoupledProofTests(unittest.TestCase):
    def test_multiple_states_and_partial_observation(self):
        for count in (2,3,4):
            for subset in (False,True):
                self.assertIsNotNone(plan(graph(count=count,subset=subset)))
        for kwargs in ({'count':5},{'masked':True},{'shift':True},{'changing_capture':True}):
            self.assertIsNone(plan(graph(**kwargs)))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeCoupledTests(unittest.TestCase):
    def test_special_values_in_coupled_states(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'special')
        kernel=graph(7,19,4)
        values=np.array([0.,-0.,1e20,-1e20,np.inf,-np.inf,np.nan,1e-30],dtype='f4')
        inputs={f'x{i}':np.resize(np.roll(values,i),(7,19)) for i in range(4)}
        inputs['a']=np.ones((6,19),dtype='f4')
        with np.errstate(all='ignore'):expected=kernel.interpret(**inputs)
        for backend in ('c','llvm'):
            planned=compiler.plan(kernel,backend=backend,target=Target.host())
            exe=compiler.build(kernel,backend=backend,schedule=Schedule(**planned['schedule']))
            call=exe.prepare(**inputs);call()
            self.assertEqual(exe.workspace_bytes,0)
            for got,want in zip(call.outputs,expected):
                np.testing.assert_array_equal(np.isnan(got),np.isnan(want))
                finite=~np.isnan(want)
                np.testing.assert_array_equal(got[finite].view('u4'),want[finite].view('u4'))

    def test_layouts_guards_and_old_state_semantics(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'coupled')
        for rows,width,count,subset,invariant in ((2,1,2,False,False),(7,19,2,False,True),(13,33,4,False,False),(7,19,3,True,True)):
            kernel=graph(rows,width,count,subset=subset,invariant=invariant)
            rng=np.random.default_rng(96)
            raw={f'x{i}':rng.normal(size=(rows,width)).astype('f4') for i in range(count)}
            raw['a']=rng.normal(size=(rows-1,width)).astype('f4')
            if invariant:raw['bias']=rng.normal(size=(width,)).astype('f4')
            for backend in ('c','llvm'):
                planned=compiler.plan(kernel,backend=backend,target=Target.host())
                exe=compiler.build(kernel,backend=backend,schedule=Schedule(**{**planned['schedule'],'output_layout':'strided'}))
                self.assertEqual(exe.workspace_bytes,0)
                for layout in ('plain','reverse','transpose'):
                    inputs={n:(v if layout=='plain' else v[...,::-1] if layout=='reverse' else np.ascontiguousarray(v.T).T) for n,v in raw.items()}
                    expected=kernel.interpret(**inputs);before={n:v.copy() for n,v in inputs.items()}
                    for mode in ('plain','reverse','transpose','padded'):
                        storage=[destination(w.shape,'f4',mode) for w in expected]
                        call=exe.prepare(**inputs,outputs=[s[1] for s in storage])
                        for _ in range(2):
                            call()
                            for (original,out,touched),want in zip(storage,expected):
                                np.testing.assert_array_equal(out.view('u4'),want.view('u4'))
                                np.testing.assert_array_equal(original[~touched],93)
                            for n,v in inputs.items():np.testing.assert_array_equal(v.view('u4'),before[n].view('u4'))
