"""Skip irrelevant BF16 passes without changing lowered programs or ownership."""
import copy
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sve
from aks.half_conversion import needs_bfloat_simplification
from aks.lowering import Instruction, Value
from test_auto_schedule import TARGET


class BfloatPassGateTests(unittest.TestCase):
    def test_nested_body_and_setup_forms(self):
        for op, attrs, expected in (
                ('arm_bfloat_round', {}, True),
                ('arm_half_bits', {'storage': 'bf16'}, True),
                ('arm_half_bits', {'storage': 'f16'}, False),
                ('arm_cast', {'target': 'bf16'}, False),
                ('arm_gather', {'storage': 'bf16'}, False)):
            ins = Instruction(op, attrs=attrs)
            for body, setup in (([ins], []), ([], [ins]),
                                ([Instruction('if_values', body=[ins])], []),
                                ([], [Instruction('while', body=[ins])])):
                self.assertEqual(needs_bfloat_simplification(body, setup), expected)
        self.assertFalse(needs_bfloat_simplification([], []))

    def test_deep_walk_and_ir_is_untouched(self):
        result = Instruction('arm_half_bits', attrs={'storage': 'bf16'})
        for _ in range(1500):
            result = Instruction('scope', body=[result])
        self.assertTrue(needs_bfloat_simplification([result]))
        plain = [Instruction('use', args=(Value('v', 'vf32'),),
                             attrs={'nested': [{'storage': 'bf16'}]})]
        before = copy.deepcopy(plain)
        self.assertFalse(needs_bfloat_simplification(plain))
        self.assertEqual(plain, before)

    def test_regular_sve_programs_equal_preceding_pass(self):
        from aks.half_conversion import simplify_bfloat_rounding
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        for dtype in ('f32', 'f16', 'bf16', 'i32'):
            x = input_tensor('x', (7, 19), dtype)
            graph = Kernel('pass_gate', x + x)
            with patch('aks.half_conversion.needs_bfloat_simplification', return_value=True):
                previous = lower_sve(graph, schedule, TARGET)
            with patch('aks.half_conversion.simplify_bfloat_rounding',
                       wraps=simplify_bfloat_rounding) as simplify:
                current = lower_sve(graph, schedule, TARGET)
            self.assertEqual(current, previous)
            if dtype == 'bf16':
                self.assertGreater(simplify.call_count, 0)
            else:
                self.assertEqual(simplify.call_count, 0)
            current.body[0].attrs['mutation_probe'] = True
            self.assertNotEqual(current, previous)


if __name__ == '__main__':
    unittest.main()
