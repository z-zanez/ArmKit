import unittest

from aks import Kernel, input_tensor
from aks.assertions import after
from aks.column_schedule import preferred
from aks.region_operands import operand_consumers


class EarlyColumnScheduleTests(unittest.TestCase):
    def setUp(self):
        self.x = input_tensor('x', (17, 31))
        self.w = input_tensor('w', (17, 15))
        self.token = input_tensor('effect', (), 'i32')
        self.value = self.x * self.x
        self.product = self.value.T @ self.w

    def plan(self, outputs, order, *, complete=(), prepared=()):
        graph = Kernel('column_order', outputs)
        return preferred([(n,) for n in order], set(prepared), (),
                         operand_consumers(graph.nodes), set(outputs), set(complete).__contains__)

    def test_closed_map_and_prepared_or_public_value(self):
        total = self.value.sum(0)
        outputs = (self.product, total)
        self.assertEqual(self.plan(outputs, outputs), (self.value,))
        self.assertEqual(self.plan(outputs + (self.value,), outputs), ())
        self.assertEqual(self.plan(outputs, outputs, prepared=(self.product.args[0],)), ())
        self.assertEqual(self.plan(outputs, (total, self.product)), ())

    def test_effect_available_at_reduction_but_not_at_matrix(self):
        total = after(self.token, self.value).sum(0)
        outputs = (self.product, total)
        self.assertEqual(self.plan(outputs, (self.product, self.token, total)), ())
        self.assertEqual(self.plan(outputs, (self.token, self.product, total)), (self.value,))
        self.assertEqual(self.plan(outputs, outputs, complete=(self.token,)), (self.value,))

    def test_effect_in_pointwise_input_must_already_be_available(self):
        value = after(self.token, self.x) * self.x
        product = value.T @ self.w
        total = value.sum(0)
        outputs = (product, total)
        self.assertEqual(self.plan(outputs, outputs), ())
        self.assertEqual(self.plan(outputs, outputs, complete=(self.token,)), (value,))

    def test_additional_matrix_use_blocks_early_schedule(self):
        second = self.value.T @ input_tensor('other', (17, 13))
        total = self.value.sum(0)
        outputs = (self.product, second, total)
        self.assertEqual(self.plan(outputs, outputs), ())
