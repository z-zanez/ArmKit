"""Register-bounded reuse of costly row-invariant arithmetic."""
import unittest

from aks import Kernel, Schedule, Target, input_tensor
from aks.sve_broadcast_reuse import retained_vectors, output


def graph(height, width, operation='div', *, combined=True):
    x = input_tensor('x', (height, width+1))
    a = input_tensor('a', (1, width))
    b = input_tensor('b', (1, width))
    scale = a/b if operation == 'div' else a.sqrt() if operation == 'sqrt' else a*b
    result = (x[:, 1:]-x[:, :-1])*scale
    if combined:
        heavy = ((1+a*a)/(2+a*a)).sqrt()
        result = result+(x[:, 1:]+x[:, :-1])*heavy
    return Kernel('invariant_neighborhood', result)


class BroadcastReuseTests(unittest.TestCase):
    def test_expensive_operations_and_cheap_multiply(self):
        for operation in ('div', 'sqrt', 'mul'):
            kernel = graph(7, 19, operation)
            chosen = retained_vectors(kernel.outputs, kernel.outputs[0].shape)
            self.assertEqual(len(chosen), 1+int(operation != 'mul'))

    def test_short_expression_does_not_change_traversal(self):
        for operation in ('div','sqrt','mul'):
            kernel = graph(7,19,operation,combined=False)
            self.assertFalse(retained_vectors(kernel.outputs,kernel.outputs[0].shape))

    def test_register_budget_preserves_arithmetic_heavy_candidate(self):
        a = input_tensor('a', (1, 19))
        b = input_tensor('b', (1, 19))
        heavy = (((a+1)*(a+2)+(a+3)*(a+4))*(a+5)+(a+6))*(a+7)
        values = [heavy, *(a/(b+i+1) for i in range(6))]
        chosen = retained_vectors(values, (7, 19))
        self.assertEqual(len(chosen), 4)
        self.assertIn(heavy, chosen)

    def test_only_repeated_axis_is_hoisted(self):
        a = input_tensor('a', (7, 19))
        b = input_tensor('b', (7, 1))
        self.assertFalse(retained_vectors((a/b,), (7, 19)))

    def test_division_is_outside_row_loop(self):
        from aks.sve_affine_reads import AffineReadLowerer
        from aks.transforms import common_subexpressions
        from test_sve_exp import instructions
        kernel = common_subexpressions(graph(7, 19))
        lowerer = AffineReadLowerer(kernel, Schedule(matrix_engine='sve', tile=(1,16,1)),
            Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))
        lowerer.contiguous_reads = True
        lowerer.read_axes = set()
        body = output(lowerer, tuple(enumerate(kernel.outputs)))
        self.assertIsNotNone(body)
        repeated = [i for i in instructions(body) if i.op == 'for' and i.attrs['extent'] == 7]
        self.assertEqual(len(repeated), 1)
        self.assertNotIn('arm_div', [i.op for i in instructions(repeated[0].body)])
        self.assertIn('arm_div', [i.op for i in instructions(body)])
