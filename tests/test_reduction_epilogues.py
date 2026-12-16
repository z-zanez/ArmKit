"""Reuse column statistics only in coordinate-preserving output expressions."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from aks.sve_producer_reduction import plan


def graph(shape=(7,33), axis=0, keepdims=False, include_statistic=True):
    x=input_tensor('x',shape)
    value=(x*x+1).sqrt()
    total=value.sum(axis,keepdims,order='ordered')
    state=input_tensor('state',total.shape)
    rate=total+state
    updated=state+.0625*rate
    average=.5*(1.2*updated+.8*state)
    return Kernel('reduction_epilogues',(value,*((total,) if include_statistic else ()),
                                       updated,average,rate,state+updated))


class ReductionEpilogueTests(unittest.TestCase):
    def test_direct_and_hidden_statistics(self):
        for keep in (False,True):
            for exported in (False,True):
                kernel=graph((3,7,33),1,keep,exported)
                selection=plan(kernel)
                self.assertIsNotNone(selection)
                self.assertEqual(len(selection.epilogues),5 if exported else 4)
                self.assertEqual(selection.reduction_output,1 if exported else None)

    def test_transposed_statistics_and_feedback_into_producer_decline(self):
        x=input_tensor('x',(3,3,17))
        value=x*x
        total=value.sum(2,order='ordered')
        self.assertIsNone(plan(Kernel('terminal',(value,total.transpose(1,0)))))
        x=input_tensor('y',(3,7,3))
        value=x*x
        total=value.sum(1,order='ordered')
        self.assertIsNone(plan(Kernel('transposed',(value,total.transpose(1,0)))))
        total=value.sum(1,True,order='ordered')
        self.assertIsNone(plan(Kernel('feedback',(value,total,value-total))))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeReductionEpilogueTests(unittest.TestCase):
    def test_independent_axes_broadcasts_and_output_views(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'epilogues')
        for shape,axis,keep,exported in (((7,33),0,False,True),((3,7,19),1,True,False),
                                        ((3,7,19),0,False,False)):
            kernel=graph(shape,axis,keep,exported)
            raw=np.random.default_rng(311).normal(size=shape).astype('f4')
            state_shape=tuple(1 if i==axis else d for i,d in enumerate(shape)) if keep else tuple(d for i,d in enumerate(shape) if i!=axis)
            state=np.random.default_rng(312).normal(size=state_shape).astype('f4')
            for backend in ('c','llvm'):
                planned=compiler.plan(kernel,backend=backend,target=Target.host())
                self.assertEqual(planned['schedule']['matrix_engine'],'sve')
                exe=compiler.build(kernel,backend=backend,schedule=Schedule(**{**planned['schedule'],'output_layout':'strided'}))
                self.assertEqual(exe.workspace_bytes,0)
                for x in (raw,raw[...,::-1],np.ascontiguousarray(raw.swapaxes(-1,-2)).swapaxes(-1,-2)):
                    before=x.copy()
                    expected=kernel.interpret(x=x,state=state)
                    for mode in ('plain','reverse','transpose','padded'):
                        stores=[destination(want.shape,'f4',mode) for want in expected]
                        call=exe.prepare(x=x,state=state,outputs=[s[1] for s in stores])
                        for _ in range(2):
                            call()
                            for (storage,out,touched),want in zip(stores,expected):
                                np.testing.assert_array_equal(out.view('uint32'),want.view('uint32'))
                                np.testing.assert_array_equal(storage[~touched],93)
                            np.testing.assert_array_equal(x.view('uint32'),before.view('uint32'))
