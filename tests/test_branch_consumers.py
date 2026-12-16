import unittest
from dataclasses import replace

from aks.branch_consumers import lower_exp_consumers
from aks.lowering import Instruction, Value


class Driver:
    counter = 100

    def value(self, dtype):
        self.counter += 1
        return Value('fresh' + str(self.counter), dtype)

    def emit(self, block, op, dtype, *args, **attrs):
        value = self.value(dtype)
        block.append(Instruction(op, value, args, attrs))
        return value

    def const(self, block, number, dtype):
        return self.emit(block, 'constant', dtype, value=number)


class BranchConsumerTests(unittest.TestCase):
    def setUp(self):
        self.pg, self.other = Value('pg', 'vpred'), Value('other', 'vpred')
        self.x, self.y = Value('x', 'vf32'), Value('y', 'vf32')
        self.condition = Value('condition', 'bool')
        self.fast, self.slow, self.result, self.rounded = [Value(name, 'vf32')
            for name in ('fast', 'slow', 'result', 'rounded')]
        self.branch = Instruction('if_values', args=(self.condition, self.fast, self.slow),
            attrs={'results': (self.result,), 'then_count': 1, 'math_group': 'exp-values'},
            body=[Instruction('arm_fma', self.fast, (self.pg, self.x, self.x, self.y)),
                  Instruction('arm_add', self.slow, (self.pg, self.x, self.y))])
        self.rounding = Instruction('arm_bfloat_round', self.rounded, (self.pg, self.result))
        self.offset, self.bits = Value('offset', 'i64'), Value('bits', 'vi32')
        self.tail = [self.rounding,
            Instruction('arm_half_bits', self.bits, (self.pg, self.rounded), {'storage': 'bf16'}),
            Instruction('arm_workspace_store_i32', args=(self.pg, self.offset, self.bits))]

    def test_branch_exports_and_effects(self):
        for live in ({self.rounded}, {self.result, self.rounded}, set()):
            with self.subTest(live=live):
                changed = lower_exp_consumers(Driver(), [self.branch, *self.tail], live)
                self.assertEqual(len(changed), 1)
                branch = changed[0]
                self.assertEqual(set(branch.attrs['results']), live)
                self.assertEqual(len(branch.args), 1 + 2 * len(live))
                split = branch.attrs['then_count']
                for arm in (branch.body[:split], branch.body[split:]):
                    self.assertEqual(sum(ins.op == 'arm_workspace_store_i32' for ins in arm), 1)
                    local = {ins.result for ins in arm if ins.result is not None}
                    self.assertFalse(local & {self.rounded, self.bits})
                    self.assertEqual(len(local), sum(ins.result is not None for ins in arm))
                self.assertFalse(any(ins.op == 'arm_bfloat_round' for ins in branch.body[:split]))
                self.assertEqual(sum(ins.op == 'arm_bfloat_round' for ins in branch.body[split:]), 1)
        self.assertEqual(len(self.branch.body), 2)

    def test_reject_unproved_inputs_and_unknown_effects(self):
        suffix = Value('suffix', 'vf32')
        tails = (
            [Instruction('arm_bfloat_round', self.rounded, (self.other, self.result))],
            [Instruction('arm_add', suffix, (self.pg, self.result, self.y)),
             Instruction('arm_bfloat_round', self.rounded, (self.pg, suffix))],
            [*self.tail, Instruction('check', args=(self.condition,))],
            [*self.tail, Instruction('if', args=(self.condition,), body=[self.rounding])],
            [self.rounding, *[Instruction('constant', Value('c' + str(i), 'i32'), attrs={'value': i})
                             for i in range(128)]],
        )
        for tail in tails:
            with self.subTest(tail=tail):
                original = [self.branch, *tail]
                self.assertEqual(lower_exp_consumers(Driver(), original, {self.rounded}), original)

    def test_nested_reduction_preserves_live_result(self):
        nested = Instruction('reduce_group', args=(self.rounded,),
            attrs={'results': (Value('outer', 'vf32'),)}, body=[self.branch, *self.tail])
        changed = lower_exp_consumers(Driver(), [nested])
        self.assertEqual(changed[0].body[0].attrs['results'], (self.rounded,))
        store = Instruction('arm_workspace_store', args=(self.pg, self.offset, self.result))
        changed = lower_exp_consumers(Driver(), [self.branch, *self.tail, store])
        self.assertEqual(changed[0].attrs['results'], ())
        self.assertEqual(sum(ins.op == 'arm_workspace_store' for ins in changed[0].body), 2)

    def test_normal_exp_fact_does_not_depend_on_last_opcode(self):
        branch = replace(self.branch, attrs={**self.branch.attrs, 'normal_exp_predicate': self.pg},
                         body=[Instruction('arm_fexpa', self.fast, (self.x,)), self.branch.body[1]])
        changed = lower_exp_consumers(Driver(), [branch, *self.tail], {self.rounded})
        self.assertEqual(len(changed), 1)
        fused = changed[0]
        self.assertNotIn('normal_exp_predicate', fused.attrs)
        self.assertFalse(any(i.op == 'arm_bfloat_round' for i in fused.body[:fused.attrs['then_count']]))
        self.assertTrue(any(i.op == 'arm_bfloat_round' for i in fused.body[fused.attrs['then_count']:]))
        # Without a normal-range fact an unpredicated result cannot qualify.
        unproved = replace(branch, attrs=self.branch.attrs)
        original = [unproved, *self.tail]
        self.assertEqual(lower_exp_consumers(Driver(), original, {self.rounded}), original)

    def test_normal_exp_fact_rejects_other_lanes_and_suffixes(self):
        for predicate in (self.other, self.x):
            branch = replace(self.branch, attrs={**self.branch.attrs, 'normal_exp_predicate': predicate})
            original = [branch, *self.tail]
            self.assertEqual(lower_exp_consumers(Driver(), original, {self.rounded}), original)
        branch = replace(self.branch, attrs={**self.branch.attrs, 'normal_exp_predicate': self.pg})
        suffix = Value('overflowing_suffix', 'vf32')
        original = [branch, Instruction('arm_mul', suffix, (self.pg, self.result, self.y)),
                    Instruction('arm_bfloat_round', self.rounded, (self.pg, suffix))]
        self.assertEqual(lower_exp_consumers(Driver(), original, {self.rounded}), original)


if __name__ == '__main__':
    unittest.main()
