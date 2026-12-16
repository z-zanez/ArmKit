from copy import deepcopy
from dataclasses import replace
import unittest

from aks import Kernel, Schedule, input_tensor
from aks.lowering import Instruction, Lowerer
from aks.loop_bounds import tighten_loop_bounds
from test_loop_bounds import execute, fixture


class BranchLoopBoundsTests(unittest.TestCase):
    def test_each_arm_proves_its_own_predicate_without_exporting_facts(self):
        lowerer = Lowerer(Kernel('branch_bounds', input_tensor('x', (1,))), Schedule())
        lowerer.schedule = Schedule(matrix_engine='sve')
        lowerer.lanes = 16
        body, yes, no = [], [], []
        flag = lowerer.value('bool')
        large = lowerer.const(yes, 32)
        small = lowerer.const(no, 7)
        lowerer.emit(yes, 'arm_predicate', 'vpred', large)
        lowerer.emit(no, 'arm_predicate', 'vpred', small)
        merged = lowerer.value('i64')
        body.append(Instruction('if_values', args=(flag, large, small),
                                attrs={'results': (merged,), 'then_count': len(yes)}, body=yes+no))
        lowerer.emit(body, 'arm_predicate', 'vpred', merged)
        before = deepcopy(body)
        result = tighten_loop_bounds(lowerer, body)
        self.assertTrue(result[0].body[1].attrs['proven_full'])
        self.assertNotIn('proven_full', result[0].body[-1].attrs)
        self.assertNotIn('proven_full', result[1].attrs)
        self.assertEqual(body, before)
        self.assertEqual(tighten_loop_bounds(lowerer, result), result)

    def test_inserted_preheader_preserves_branch_boundary_and_effects(self):
        for flag in (False, True):
            lowerer, body = fixture(1025, 1024, 16)
            outer = body[0]
            original_loop = outer.body[-1]
            predicate = lowerer.value('bool')
            branch = Instruction('if_values', args=(predicate,), attrs={'results': (), 'then_count': 1},
                                 body=[original_loop])
            body[0] = replace(outer, body=outer.body[:-1]+[branch])
            result = tighten_loop_bounds(lowerer, body)
            transformed = result[0].body[-1]
            self.assertGreater(transformed.attrs['then_count'], 1)
            self.assertEqual(transformed.attrs['then_count'], len(transformed.body))

            def selected(block):
                out = []
                for ins in block:
                    if ins.op == 'if_values':
                        split = ins.attrs['then_count']
                        out.extend(selected(ins.body[:split] if flag else ins.body[split:]))
                    else:
                        out.append(replace(ins, body=selected(ins.body)))
                return out

            self.assertEqual(execute(selected(body))[0], execute(selected(result))[0])
            self.assertLessEqual(execute(selected(result))[1], execute(selected(body))[1])


if __name__ == '__main__':
    unittest.main()
