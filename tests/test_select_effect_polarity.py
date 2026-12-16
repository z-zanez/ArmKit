import unittest

from aks import input_tensor, select
from aks.assertions import after


class SelectEffectPolarityTests(unittest.TestCase):
    def test_same_effect_matches_positive_form(self):
        mask = input_tensor("mask", (8,), "bool")
        token = input_tensor("token", (), "i32")
        value = input_tensor("value", (8,))
        ready = after(token, mask)
        result = select(after(token, ~ready), 0.0, value)
        self.assertIs(result.args[0], ready)
        self.assertIs(result.args[1], value)

    def test_distinct_effects_remain_ordered(self):
        mask = input_tensor("mask", (8,), "bool")
        first = input_tensor("first", (), "i32")
        second = input_tensor("second", (), "i32")
        value = input_tensor("value", (8,))
        ordered = after(second, ~after(first, mask))
        result = select(ordered, 0.0, value)
        self.assertIs(result.args[0], ordered)
        self.assertIs(result.args[2], value)
