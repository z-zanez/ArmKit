import ctypes
import unittest
import numpy as np
from aks import Kernel, Schedule, input_tensor
from aks.partition import partition
from aks.tensor_plan import affine_view, binding_view


class TensorPlanTests(unittest.TestCase):
    def compare(self, view, source, expected):
        self.assertEqual(tuple(view['shape']), expected.shape)
        strides = np.array(source.strides)//source.itemsize
        offset = sum(a*b for a,b in zip(view['origin'],strides))
        derived = [sum(a*b for a,b in zip(row,strides)) for row in view['strides']]
        for coordinate in np.ndindex(expected.shape):
            address = source.ctypes.data+(offset+sum(a*b for a,b in zip(coordinate,derived)))*source.itemsize
            actual = np.ctypeslib.as_array((ctypes.c_float*1).from_address(int(address)))[0]
            self.assertEqual(actual,expected[coordinate])

    def test_composed_index_transpose_newaxis(self):
        x = input_tensor('x',(7,9))
        node = x[::-2,1:8:2].T[1:,None,::-1]
        source = np.arange(126,dtype=np.float32).reshape(7,18)[:,::2]
        self.compare(affine_view(node,('x',)),source,source[::-2,1:8:2].T[1:,None,::-1])

    def test_integer_and_empty(self):
        x = input_tensor('x',(7,9))
        source = np.arange(63,dtype=np.float32).reshape(7,9)
        for node,expected in ((x[-1,-2],source[-1,-2]),(x[:0,::-1],source[:0,::-1])):
            self.compare(affine_view(node,('x',)),source,expected)

    def test_parallel_bindings_match_existing_plan(self):
        x = input_tensor('x',(7,9))
        kernel = Kernel('views',x[::-1,::2].T*2)
        plan = partition(kernel,Schedule(threads=2,task_rows=2))
        source = np.arange(63,dtype=np.float32).reshape(7,9)
        for task in plan.tasks:
            for binding in task.bindings:
                self.compare(binding_view(binding,('x',)),source,binding.resolve({'x':source}))


if __name__ == '__main__': unittest.main()
