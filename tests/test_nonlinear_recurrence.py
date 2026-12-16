"""Non-atmospheric logarithmic state updates retain ordered SVE state."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import input_tensor, kernel, jit
from aks.runtime import Compiler
from aks.sve_indexed_recurrence import plan
import aks.sve_indexed_recurrence as lowering


def logarithmic_filter(initial, signal):
    state = initial
    for step in range(1, initial.shape[0]):
        value = state[step-1]*.5 + signal[step-1]*.125
        state = state.updated(step, (value.abs()+1.).log())
    return state


def coupled_log_filter(initial, second, signal):
    first = initial
    other = second
    for step in range(1, initial.shape[0]):
        value = (first[step-1].abs()+other[step-1].abs()+1.).log()
        next_other = (other[step-1]*.25+signal[step-1]).abs()
        first = first.updated(step,value)
        other = other.updated(step,(next_other+1.).log())
    return first, other


class LogarithmicProofTests(unittest.TestCase):
    def test_logarithmic_state_is_recognized(self):
        for definition,count in ((logarithmic_filter,2),(coupled_log_filter,3)):
            graph = kernel(definition).trace(*(input_tensor('input_'+str(index),(9,17)) for index in range(count)))
            self.assertIsNotNone(plan(graph))
            with patch.object(lowering,'_POINTWISE',lowering._POINTWISE-{'log'}):
                self.assertIsNone(plan(graph))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeLogarithmicTests(unittest.TestCase):
    def test_special_values_layouts_and_replay(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'logarithmic')
        values = np.array([0.,-0.,1.,-1.,1e30,1e-30,np.inf,-np.inf,np.nan],'f4')
        for definition,count in ((logarithmic_filter,2),(coupled_log_filter,3)):
            for backend in ('c','llvm'):
                for shape in ((1,1),(9,17)):
                    arrays = [np.resize(np.roll(values,index),shape)[:,::-1] for index in range(count)]
                    preserved = [value.copy() for value in arrays]
                    calls,functions = [],[]
                    for old in (True,False):
                        allowed = lowering._POINTWISE-{'log'} if old else lowering._POINTWISE
                        with patch.object(lowering,'_POINTWISE',allowed):
                            function = jit(definition,backend=backend,compiler=compiler)
                            functions.append(function)
                            calls.append(function.prepare(*arrays))
                    for _ in range(2):
                        actual = [call() for call in calls]
                        actual = [value if isinstance(value,tuple) else (value,) for value in actual]
                        for before,after in zip(*actual):
                            np.testing.assert_array_equal(np.isnan(before),np.isnan(after))
                            valid = ~np.isnan(before)
                            np.testing.assert_array_equal(before[valid].view('u4'),after[valid].view('u4'))
                        for array,original in zip(arrays,preserved):
                            np.testing.assert_array_equal(array.view('u4'),original.view('u4'))
                    for call in calls: call.close()
                    for function in functions: function.close()
