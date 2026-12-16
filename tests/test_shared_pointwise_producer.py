"""Prove inputs may be read during a shared reduction/packing traversal."""
from types import SimpleNamespace
import unittest

from aks import input_tensor
from aks.consumer_reduction import _ready_pointwise_map


class SharedPointwiseProducerTests(unittest.TestCase):
    def test_matrix_result_has_to_be_ready_before_the_map(self):
        x = input_tensor('x', (17, 8))
        weights = input_tensor('w', (8, 31))
        product = x @ weights
        value = product * .125 + .25
        driver = SimpleNamespace(materialized={}, filling_materialized=set(),
                                 region_values={}, completed_capture_effect=lambda token: False)
        self.assertFalse(_ready_pointwise_map(driver, value))
        driver.materialized[product] = (0, 'f32')
        self.assertTrue(_ready_pointwise_map(driver, value))
        driver.filling_materialized.add(product)
        self.assertFalse(_ready_pointwise_map(driver, value))

    def test_shared_pointwise_subexpression_needs_no_snapshot(self):
        x = input_tensor('x', (17, 31))
        square = x * x
        driver = SimpleNamespace(materialized={}, filling_materialized=set(),
                                 region_values={}, completed_capture_effect=lambda token: False)
        self.assertTrue(_ready_pointwise_map(driver, square + square))
        self.assertFalse(_ready_pointwise_map(driver, x))
