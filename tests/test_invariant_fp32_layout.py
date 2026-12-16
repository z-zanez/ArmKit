"""Private FP32 layouts refresh per invocation and respect loop state changes."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from aks import Kernel, Schedule, for_loop, input_tensor
from aks.assertions import after
from aks.region_sme import RegionSMELowerer
from test_auto_schedule import TARGET,offline_compiler


def fixture(left=True):
    x=input_tensor('x',(48,33))
    w=input_tensor('w',(48,48) if left else (33,33))
    count=input_tensor('count',(),'i32')
    token=input_tensor('token',(),'i32')
    def body(i,state,weight,order):
        weight=after(order,weight)
        return weight@state if left else state@weight.T
    return Kernel('invariant_layout',for_loop(count,x,body,captures=(w,token)))


class InvariantLayoutTests(unittest.TestCase):
    def test_guard_selected_in_both_backends(self):
        compiler=offline_compiler()
        original=RegionSMELowerer.invariant_fp32_layout
        for backend in ('c','llvm'):
            for left in (True,False):
                selected=[]
                def track(driver,operand,body):
                    result=original(driver,operand,body)
                    if result is not body:selected.append(operand.shape)
                    return result
                with patch.object(RegionSMELowerer,'invariant_fp32_layout',track):
                    compiler._source(fixture(left),backend,Schedule(matrix_engine='sme',tile=(16,64,32)),TARGET)
                self.assertTrue(selected)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker required')
class InvariantLayoutNativeTests(unittest.TestCase):
    def test_guarded_layouts_match_unretained_on_fresh_inputs_and_zero_trips(self):
        import numpy as np
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'invariant-fp32-layout-cache')
        rng=np.random.default_rng(202611024)
        for backend in ('c','llvm'):
            for left in (True,False):
                graph=fixture(left)
                schedule=Schedule(matrix_engine='sme',tile=(16,64,32),workspace_reuse=True,state_rotation=True)
                with patch.object(RegionSMELowerer,'invariant_fp32_layout',lambda driver,operand,body:body):
                    old=compiler.build(graph,backend=backend,schedule=schedule).native(compiler)
                new=compiler.build(graph,backend=backend,schedule=schedule).native(compiler)
                x=guarded_copy(rng.normal(0,.1,(48,33)).astype('f4'))
                w=guarded_copy(rng.normal(0,.02,(48,48) if left else (33,33)).astype('f4'))
                count=guarded_copy(np.array(0,'i4'))
                token=guarded_copy(np.array(0,'i4'))
                outs=[guarded_empty(x.array.shape,'f4') for _ in (old,new)]
                scratch=[guarded_empty(e.workspace_bytes,'u1') for e in (old,new)]
                bindings=dict(x=x.array[:,::-1],w=w.array[::-1],count=count.array,token=token.array)
                calls=[e.prepare(**bindings,outputs=(out.array,),workspace=ws.array) for e,out,ws in zip((old,new),outs,scratch)]
                for n in (0,1,2,5):
                    count.array[...]=n
                    for replay in range(2):
                        x.array[...]=rng.normal(0,.1,x.array.shape)
                        w.array[...]=rng.normal(0,.02,w.array.shape)
                        before=(x.array.copy(),w.array.copy())
                        for ws in scratch:ws.array.fill(0xa5)
                        for call in calls:call()
                        np.testing.assert_array_equal(outs[0].array.view('u4'),outs[1].array.view('u4'))
                        np.testing.assert_allclose(outs[1].array,graph.interpret(**bindings)[0],rtol=2e-5,atol=2e-7)
                        np.testing.assert_array_equal(x.array,before[0])
                        np.testing.assert_array_equal(w.array,before[1])
                        for g in (x,w,count,token,*outs,*scratch):g.check()


if __name__=='__main__':unittest.main()
