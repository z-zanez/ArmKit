import unittest
import numpy as np
from aks import Kernel, fft, input_tensor
from aks.control_flow import loop_region


class InternalIndexProofTests(unittest.TestCase):
    def test_butterfly_indices_stay_within_axis(self):
        for length in (1,2,3,5,9,15,31,63,96,127,128,257):
            plan = fft.plan_fft(length)
            size = plan.work_length
            self.assertEqual(sorted(plan.permutation),list(range(size)))
            positions = np.arange(size)
            for stage in range(size.bit_length()-1):
                half = 1 << stage
                first = positions//(2*half)*(2*half)+positions%half
                second = first+half
                self.assertTrue(np.all((first>=0)&(second<size)))
            mirror = length-np.arange(length//2+1,length)
            self.assertTrue(np.all((mirror>=0)&(mirror<length//2+1)))

    def test_internal_transforms_have_no_redundant_axis_scan(self):
        for length in (1,7,32,63,96):
            real = input_tensor('real',(2,length))
            graph = Kernel('transform',fft.fft(real))
            self.assertFalse(any(n.op=='bounds_check' for n in graph.semantic_nodes))
            for node in graph.nodes:
                if node.op=='loop_result':
                    self.assertFalse(any(n.op=='bounds_check' for n in loop_region(node).nodes))
            index = input_tensor('index',(2,),'i32')
            checked = Kernel('public',real.take(index,axis=-1))
            self.assertTrue(any(n.op=='bounds_check' for n in checked.semantic_nodes))


if __name__=='__main__': unittest.main()
