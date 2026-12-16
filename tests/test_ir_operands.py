"""Shared operand traversal used by dependency, grouping and preparation passes."""
import unittest

from aks.lowering import Value, iter_values


class OperandTraversalTests(unittest.TestCase):
    def test_nested_metadata_preserves_order_duplicates_and_identity(self):
        a, b = Value('a', 'i64'), Value('b', 'vpred')
        items = tuple(iter_values((a, {'predicate': b, 'nested': [None, a]}, 7)))
        self.assertEqual(items, (a, b, a))
        self.assertIs(items[0], a)
        self.assertIs(items[2], a)

    def test_dictionary_keys_and_non_operand_objects_are_not_visited(self):
        a = Value('a', 'i64')
        self.assertEqual(list(iter_values({a: 'metadata'})), [])
        self.assertEqual(list(iter_values({a})), [])
        self.assertEqual(list(iter_values(None)), [])

    def test_all_consumers_use_the_same_implementation(self):
        from aks import pipeline_dependencies, pointwise_groups, preparation_demand
        for module in (pipeline_dependencies, pointwise_groups, preparation_demand):
            self.assertIs(module._values, iter_values)


if __name__ == '__main__':
    unittest.main()
