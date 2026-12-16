import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel,input_tensor,Schedule,Target
from aks.runtime import Compiler
from aks.sve_checked_outputs import plan
from aks.testing import guarded_copy,guarded_empty

def graph(shape,op='min',dtype='i32'):
    x=input_tensor('x',shape)
    raw=(x*x+0.5).sqrt()
    condition=(x>0)&(raw<1e10)
    numeric=condition.cast(dtype).reshape(int(np.prod(shape)))
    checked=numeric.min() if op=='min' else numeric.max()
    return Kernel('checked_outputs',(raw,raw/3,raw*0,raw+2,checked))

class CheckedOutputTests(unittest.TestCase):
    def test_plan_and_rejections(self):
        self.assertIsNotNone(plan(graph((3,5,29))))
        x=input_tensor('x',(4,9));k=Kernel('not_boolean',(x,x.sum(1)))
        self.assertIsNone(plan(k))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
    def test_native_outputs_and_tails(self):
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'checked-cache')
        rng=np.random.default_rng(27)
        for shape in ((3,5,29),(2,3,17),(7,)):
            for op,dtype in (('min','i32'),('max','f32')):
                kernel=graph(shape,op,dtype)
                for backend in ('c','llvm'):
                    selection=compiler.plan(kernel,backend=backend,target=Target.host())
                    self.assertEqual(selection['schedule']['matrix_engine'],'sve')
                    exe=compiler.build(kernel,backend=backend,schedule=Schedule(**selection['schedule']),target=Target.host())
                    self.assertEqual(exe.workspace_bytes,0)
                    for mode in ('positive','mixed','nan','negative'):
                        values=np.abs(rng.normal(size=shape)).astype('f4')+0.1
                        if mode=='mixed':values.flat[0]=-1
                        elif mode=='nan':values.flat[-1]=np.nan
                        elif mode=='negative':values=-values
                        x=guarded_copy(values)
                        outputs=[guarded_empty(n.shape,'i4' if n.dtype.value=='i32' else 'f4') for n in kernel.outputs]
                        call=exe.prepare(x=x.array,outputs=tuple(v.array for v in outputs));call()
                        expected=kernel.interpret(x=values)
                        for actual,reference in zip(outputs,expected):
                            np.testing.assert_array_equal(actual.array,reference)
                            actual.check()
                        x.check()

if __name__=='__main__':unittest.main()
