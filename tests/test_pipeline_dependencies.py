import unittest

from aks.lowering import Instruction, Value
from aks.pipeline_dependencies import (effects, operand_stage, accumulator_stage,
                                        validate_reordering)


class DependencyTests(unittest.TestCase):
    def test_memory_and_za_are_independent(self):
        pg, address, a, b = (Value(n, 'i64') for n in ('pg', 'address', 'a', 'b'))
        load = [Instruction('arm_load_i8', result=b, args=(pg, address))]
        compute = [Instruction('arm_mopa_i8', args=(pg, pg, a, a), attrs={'tile': 0})]
        validate_reordering(operand_stage(load), accumulator_stage(compute))
        self.assertEqual(effects(load).reads, {'memory'})
        self.assertEqual(effects(compute).writes, {'za'})

    def test_attribute_and_transitive_dependencies(self):
        a, b, c = (Value(n, 'i64') for n in ('a', 'b', 'c'))
        producer = effects([Instruction('constant', result=a, attrs={'value': 1})])
        for metadata in (a, [a], (a,), {'nested': [a]}):
            dependent = effects([Instruction('constant', result=b, attrs={'value': metadata}),
                                 Instruction('add', result=c, args=(b, b))])
            self.assertEqual(dependent.uses, {a})
            for left, right in ((producer, dependent), (dependent, producer)):
                with self.assertRaisesRegex(ValueError, 'dependency'):
                    validate_reordering(left, right)

    def test_memory_aliases_and_accumulator_conflicts(self):
        load = effects([Instruction('load', result=Value('a', 'f32'), attrs={'input': 0})])
        store = effects([Instruction('arm_store', attrs={'output': 3})])
        for left, right in ((load, store), (store, load), (store, store),
                            (effects([Instruction('arm_za_zero')]),
                             effects([Instruction('arm_mopa', attrs={'tile': 3})]))):
            with self.assertRaisesRegex(ValueError, 'conflicting effects'):
                validate_reordering(left, right)

    def test_unknown_conditional_and_wrong_stage_effects(self):
        for ins in (Instruction('opaque_call'), Instruction('atomic_add'),
                    Instruction('if', body=[Instruction('arm_mopa')])):
            with self.assertRaises(ValueError): effects([ins])
        for op in ('arm_store', 'arm_mopa', 'arm_za_zero'):
            with self.assertRaisesRegex(ValueError, 'only read memory'):
                operand_stage([Instruction(op)])
        with self.assertRaisesRegex(ValueError, 'only update ZA'):
            accumulator_stage([Instruction('load')])

    def test_ssa_order_and_duplicate_definitions(self):
        a = Value('a', 'i64')
        definition = Instruction('constant', result=a, attrs={'value': 1})
        for body in ([definition, definition],
                     [Instruction('add', result=Value('b', 'i64'), args=(a, a)), definition]):
            with self.assertRaisesRegex(ValueError, 'SSA'): effects(body)
        with self.assertRaisesRegex(ValueError, 'dependency'):
            validate_reordering(effects([definition]), effects([definition]))


if __name__ == '__main__': unittest.main()
