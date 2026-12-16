from dataclasses import replace
import unittest

from aks.lowering import Instruction, Lowerer, Value
from aks.loop_unswitch import unswitch_private_loop


def flatten(block):
    return [item for ins in block for item in (ins, *flatten(ins.body))]


class LoopUnswitchTests(unittest.TestCase):
    def setUp(self):
        self.lowerer = object.__new__(Lowerer)
        self.lowerer.counter = 100
        self.stride = Value('stride', 'i64')
        self.zero = Value('zero', 'i64')
        self.guard = Value('guard', 'bool')
        self.setup = [Instruction('stride', self.stride, attrs={'index': 0}),
                      Instruction('constant', self.zero, attrs={'value': 0}),
                      Instruction('lt', self.guard, (self.stride, self.zero))]
        self.iv = Value('row', 'i64')

    def test_folds_branches_and_select_without_speculating_loads(self):
        negate, both = Value('not', 'bool'), Value('both', 'bool')
        index, loaded = Value('index', 'i64'), Value('loaded', 'f32')
        loop = Instruction('for', attrs={'iv': self.iv, 'extent': 0, 'row_cache_slots': 1}, body=[
            Instruction('logical_not', negate, (self.guard,)),
            Instruction('logical_or', both, (self.guard, negate)),
            Instruction('select', index, (self.guard, self.iv, self.zero)),
            Instruction('if', args=(self.guard,), body=[
                Instruction('load', loaded, (index,), attrs={'input': 0}),
                Instruction('store', args=(index, loaded), attrs={'output': 0})]),
            Instruction('if', args=(negate,), body=[Instruction('store', args=(index, self.zero))]),
            Instruction('if', args=(both,), body=[Instruction('store', args=(index, self.zero))])])
        specialized = unswitch_private_loop(self.lowerer, loop, self.guard, self.setup)
        left, right = specialized[0].body[0], specialized[2].body[0]
        self.assertEqual(left.attrs['extent'], 0)
        self.assertEqual(right.attrs['extent'], 0)
        self.assertEqual(left.attrs['row_cache_slots'], 1)
        self.assertNotEqual(left.attrs['iv'], right.attrs['iv'])
        for version in (left, right):
            self.assertFalse(any(i.op in {'select', 'if'} for i in flatten(version.body)))
        self.assertEqual(sum(i.op == 'load' for i in left.body), 1)
        self.assertFalse(any(i.op == 'load' for i in right.body))
        self.assertEqual([i for i in left.body if i.op == 'load'][0].args, (left.attrs['iv'],))
        self.assertEqual([i.args[0] for i in right.body if i.op == 'store'], [self.zero, self.zero])
        # The source IR and the loop trip count are never modified.
        self.assertEqual(loop.body[2].op, 'select')
        self.assertEqual(loop.attrs['iv'], self.iv)

    def test_attribute_binders_and_workspace_annotations_are_preserved(self):
        iv, acc, result, update = (Value(n, 'f32') for n in ('i', 'acc', 'result', 'update'))
        attrs = {'iv': iv, 'acc': acc, 'extent': 3, 'result': result,
                 'workspace_reference': {'allocation': 7, 'offset': self.iv}}
        loop = Instruction('for', attrs={'iv': self.iv, 'extent': 2}, body=[
            Instruction('reduce', result, (self.zero, update), attrs, body=[
                Instruction('add', update, (acc, self.zero))])])
        original = {self.iv, iv, acc, result, update}
        specialized = unswitch_private_loop(self.lowerer, loop, self.guard, self.setup)
        seen = []
        for branch in (specialized[0], specialized[2]):
            outer, reduction = branch.body[0], branch.body[0].body[0]
            self.assertEqual(reduction.body[0].args[0], reduction.attrs['acc'])
            self.assertEqual(reduction.args[1], reduction.body[0].result)
            self.assertEqual(reduction.attrs['workspace_reference'],
                             {'allocation': 7, 'offset': outer.attrs['iv']})
            values = {outer.attrs['iv'], reduction.attrs['iv'], reduction.attrs['acc'],
                      reduction.result, reduction.body[0].result}
            self.assertFalse(values & original)
            seen.append(values)
        self.assertFalse(seen[0] & seen[1])

    def test_group_and_conditional_result_binders(self):
        iv, acc, result = Value('i', 'i64'), Value('a', 'f32'), Value('r', 'f32')
        conditional = Value('conditional', 'f32')
        loop = Instruction('for', attrs={'iv': self.iv, 'extent': 3}, body=[
            Instruction('reduce_group', args=(acc,), attrs={
                'iv': iv, 'accs': (acc,), 'results': (result,), 'extent': 2}),
            Instruction('if_values', args=(Value('live', 'bool'), result, result),
                        attrs={'results': (conditional,), 'then_count': 0}),
            Instruction('store', args=(self.iv, conditional))])
        specialized = unswitch_private_loop(self.lowerer, loop, self.guard, self.setup)
        for branch in (specialized[0], specialized[2]):
            group, choice, store = branch.body[0].body
            self.assertEqual(group.args[0], group.attrs['accs'][0])
            self.assertEqual(choice.args[1], group.attrs['results'][0])
            self.assertEqual(store.args[1], choice.attrs['results'][0])
            self.assertNotEqual(store.args[1], conditional)

    def test_conditional_values_fold_without_speculative_loads(self):
        yes, no, merged = (Value(n, 'f32') for n in ('yes', 'no', 'merged'))
        loop = Instruction('for', attrs={'iv': self.iv, 'extent': 2}, body=[
            Instruction('if_values', args=(self.guard, yes, no),
                attrs={'results': (merged,), 'then_count': 1}, body=[
                    Instruction('load', yes, (self.iv,), attrs={'input': 0}),
                    Instruction('load', no, (self.iv,), attrs={'input': 1})]),
            Instruction('store', args=(self.iv, merged))])
        specialized = unswitch_private_loop(self.lowerer, loop, self.guard, self.setup)
        for index, branch in enumerate((specialized[0], specialized[2])):
            load, store = branch.body[0].body
            self.assertEqual(load.op, 'load')
            self.assertEqual(load.attrs['input'], index)
            self.assertEqual(store.args[1], load.result)

    def test_nested_conditional_split_tracks_removed_instructions(self):
        yes, no, merged = (Value(n, 'f32') for n in ('yes', 'no', 'merged'))
        unknown = Value('unknown', 'bool')
        loop = Instruction('for', attrs={'iv': self.iv, 'extent': 2}, body=[
            Instruction('if_values', args=(unknown, yes, no),
                attrs={'results': (merged,), 'then_count': 2}, body=[
                    Instruction('if', args=(self.guard,), body=[Instruction('store', args=(self.iv, self.zero))]),
                    Instruction('load', yes, (self.iv,), attrs={'input': 0}),
                    Instruction('load', no, (self.iv,), attrs={'input': 1})]),
            Instruction('store', args=(self.iv, merged))])
        specialized = unswitch_private_loop(self.lowerer, loop, self.guard, self.setup)
        for split, branch in ((2, specialized[0]), (1, specialized[2])):
            choice = branch.body[0].body[0]
            self.assertEqual(choice.attrs['then_count'], split)
            self.assertEqual(choice.body[split].attrs['input'], 1)

    def test_rejects_effectful_or_loop_dependent_guards_and_large_loops(self):
        loop = Instruction('for', attrs={'iv': self.iv, 'extent': 2})
        for setup in ([Instruction('load', self.guard)], [],
                      [Instruction('logical_not', self.guard, (self.guard,))],
                      [Instruction('lt', self.guard, (self.iv, self.zero)), self.setup[1]]):
            self.assertIsNone(unswitch_private_loop(self.lowerer, loop, self.guard, setup))
        self.assertIsNone(unswitch_private_loop(self.lowerer, loop, self.guard, self.setup, instruction_limit=0))
        self.assertIsNone(unswitch_private_loop(self.lowerer, replace(loop, attrs={'iv': self.guard}),
                                               self.guard, self.setup))
        for op in ('while', 'arm_stream', 'arm_tile'):
            self.assertIsNone(unswitch_private_loop(self.lowerer, replace(loop, body=[Instruction(op)]),
                                                   self.guard, self.setup))


if __name__ == '__main__':
    unittest.main()
