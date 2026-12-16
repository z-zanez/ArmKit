"""Literal-mask elimination preserves evolving state, effects and public inputs."""
import unittest
import numpy as np

from aks import Kernel, arange, for_loop, input_tensor, select
from aks.assertions import after, assertion, KernelAssertionError
from aks.bounded_selects import simplify
from aks.ir import as_tensor


class BoundedSelectTests(unittest.TestCase):
    def test_iteration_proof_and_idempotence(self):
        x = input_tensor('x', (16,))
        for trips in (0, 1, 4, 5):
            original = Kernel('bounded_mask', for_loop(trips, x,
                lambda i, state: select(i*16+arange(16) < 64, state+1, as_tensor(-1,'f32'))))
            changed = simplify(original)
            expected = original.interpret(x=np.zeros(16,'f4'))[0]
            np.testing.assert_array_equal(changed.interpret(x=np.zeros(16,'f4'))[0],expected)
            self.assertEqual(simplify(changed).to_json(),changed.to_json())
            self.assertEqual(len(changed.inputs),len(original.inputs))
            if trips in (1,4):
                self.assertFalse(any(n.op == 'select' for n in changed.semantic_nodes))
            if trips == 5:
                self.assertTrue(any(n.op == 'select' for n in changed.semantic_nodes))

    def test_evolving_state_wrapping_and_negative_trips(self):
        for trips in (-1,0,1,2,4,9):
            for factor in (-3,0,4,1<<30):
                for bound in (-100,0,16,100):
                    x = input_tensor('x',(17,),'i32')
                    def body(i,state):
                        condition = (i*factor+arange(17) < bound) & (state < 50)
                        return state+select(condition,as_tensor(1,'i32'),-1)
                    original = Kernel('moving_state',for_loop(trips,x,body))
                    changed = simplify(original)
                    data = np.arange(-8,9,dtype='i4')
                    np.testing.assert_array_equal(original.interpret(x=data)[0],changed.interpret(x=data)[0])
                    Kernel.from_json(changed.to_json())

    def test_independent_eager_failures_are_not_reordered(self):
        x = input_tensor('x',(16,))
        zero = as_tensor(0,'i32')
        first = assertion(zero,False,'first','proof')
        second = assertion(zero,False,'second','proof')
        original = Kernel('failure_order',select(as_tensor(True,'bool'),after(first,x),
                                                 after(second,as_tensor(0,'f32'))))
        changed = simplify(original)
        self.assertIs(changed,original)
        with self.assertRaisesRegex(KernelAssertionError,'first'):
            changed.interpret(x=np.zeros(16,'f4'))

    def test_shared_eager_dependency_is_retained(self):
        x = input_tensor('x',(16,))
        token = assertion(as_tensor(0,'i32'),False,'shared','proof')
        original = Kernel('shared_effect',select(after(token,as_tensor(True,'bool')),
                                                 x,after(token,as_tensor(0,'f32'))))
        changed = simplify(original)
        self.assertFalse(any(n.op == 'select' for n in changed.nodes))
        with self.assertRaisesRegex(KernelAssertionError,'shared'):
            changed.interpret(x=np.zeros(16,'f4'))

    def test_float_condition_and_unselected_arithmetic_stay_eager(self):
        x = input_tensor('x',(16,))
        graphs = [Kernel('float_condition',select(((x*1e30)>0)&as_tensor(False,'bool'),
                                                  as_tensor(0,'f32'),x)),
                  Kernel('float_branch',select(as_tensor(True,'bool'),x,x.exp()))]
        for graph in graphs:
            self.assertIs(simplify(graph),graph)

    def test_public_input_abi_is_preserved(self):
        x,z = input_tensor('x',()),input_tensor('z',(),'i32')
        graph = Kernel('input_abi',select(z*0 < 1,x,as_tensor(0,'f32')))
        self.assertIs(simplify(graph),graph)


if __name__ == '__main__':
    unittest.main()
