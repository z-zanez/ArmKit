import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import input_tensor, kernel, jit
from aks.runtime import Compiler
import aks.sve_indexed_recurrence as recurrence


def nonlinear(initial, signal, operation):
    state = initial
    for step in range(1,initial.shape[0]):
        value = state[step-1]*.5+signal[step-1]*.125
        if operation=='exp': value = value.exp()
        else: value = value.tanh()
        state = state.updated(step,value)
    return state


def coupled(initial, second, signal):
    state = initial
    other = second
    for step in range(1,initial.shape[0]):
        value = state[step-1]*.25+other[step-1]*.125+signal[step-1]
        state = state.updated(step,value.tanh())
        other = other.updated(step,(-value.abs()).exp())
    return state,other


class NonlinearProofTests(unittest.TestCase):
    def test_recognizes_nonlinear_states(self):
        for operation in ('exp','tanh'):
            graph = kernel(nonlinear).trace(input_tensor('initial',(9,33)),input_tensor('signal',(9,33)),operation)
            self.assertIsNotNone(recurrence.plan(graph))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeNonlinearTests(unittest.TestCase):
    def test_special_values_tail_layouts_and_replay(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'nonlinear')
        special = np.array([0.,-0.,1.,-1.,1e30,-1e30,1e-30,np.inf,-np.inf,np.nan],'f4')
        rng = np.random.default_rng(92)
        for backend in ('c','llvm'):
            for width in (1,7,17,33):
                for operation in ('exp','tanh','coupled'):
                    arrays = [np.resize(np.roll(special,index),(9,width))[:,::-1] for index in range(3 if operation=='coupled' else 2)]
                    function = coupled if operation=='coupled' else nonlinear
                    parameters = () if operation=='coupled' else (operation,)
                    calls,functions = [],[]
                    for baseline in (True,False):
                        allowed = recurrence._POINTWISE-{'exp','tanh'} if baseline else recurrence._POINTWISE
                        with patch.object(recurrence,'_POINTWISE',allowed):
                            wrapper = jit(function,backend=backend,compiler=compiler)
                            functions.append(wrapper)
                            calls.append(wrapper.prepare(*arrays,*parameters))
                    for repeat in range(2):
                        if repeat:
                            for array in arrays: array[...] = rng.uniform(-.5,.5,array.shape)
                        preserved = [array.copy() for array in arrays]
                        outputs = [call() for call in calls]
                        outputs = [result if isinstance(result,tuple) else (result,) for result in outputs]
                        for before,after in zip(*outputs):
                            np.testing.assert_array_equal(np.isnan(before),np.isnan(after))
                            finite = ~np.isnan(before)
                            np.testing.assert_array_equal(before[finite].view('u4'),after[finite].view('u4'))
                        for original,array in zip(preserved,arrays):
                            np.testing.assert_array_equal(original.view('u4'),array.view('u4'))
                    for call in calls: call.close()
                    for wrapper in functions: wrapper.close()


if __name__=='__main__': unittest.main()
