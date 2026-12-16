"""Full SVE masks require an overflow-safe proof over the entire loop domain."""
from copy import deepcopy
from dataclasses import replace
import unittest

from aks import Kernel, Schedule, input_tensor
from aks.lowering import Instruction, Lowerer
from aks.loop_bounds import tighten_loop_bounds


def lowerer(lanes=16, engine='sve', mode='strict'):
    result = Lowerer(Kernel('proof', input_tensor('x', (1,))), Schedule())
    result.schedule = Schedule(matrix_engine=engine, math_mode=mode)
    result.lanes = lanes
    return result


class FullPredicateTests(unittest.TestCase):
    def test_all_widths_static_domains_and_tails(self):
        for lanes in (4, 8, 16, 32, 64):
            for trips in (1, 2, 3):
                for extra in (-1, 0, 1):
                    for mode in ('strict', 'fast'):
                        with self.subTest(lanes=lanes, trips=trips, extra=extra, mode=mode):
                            l = lowerer(lanes, mode=mode)
                            iv, block = l.value('i64'), []
                            offset = l.emit(block, 'mul', 'i64', iv, l.const(block, lanes))
                            remaining = l.emit(block, 'sub', 'i64', l.const(block, trips*lanes+extra), offset)
                            l.emit(block, 'arm_predicate', 'vpred', remaining)
                            body = [Instruction('for', attrs={'iv':iv, 'extent':trips}, body=block)]
                            snapshot = deepcopy(body)
                            result = tighten_loop_bounds(l, body)
                            self.assertEqual(result[0].body[-1].op, 'arm_predicate')
                            self.assertEqual(bool(result[0].body[-1].attrs.get('proven_full')), extra >= 0)
                            self.assertEqual(body, snapshot)
                            self.assertEqual(tighten_loop_bounds(l, result), result)

    def test_unknown_and_dynamic_domains_remain_masked(self):
        l = lowerer()
        for bound in (l.value('i64'), 0, -1):
            block, iv = [], l.value('i64')
            remaining = l.emit(block, 'sub', 'i64', l.const(block, 32), iv)
            l.emit(block, 'arm_predicate', 'vpred', remaining)
            body = [Instruction('for', attrs={'iv':iv, 'extent':bound}, body=block)]
            self.assertEqual(tighten_loop_bounds(l, body), body)
        block = []
        l.emit(block, 'arm_predicate', 'vpred', l.value('i64'))
        self.assertEqual(tighten_loop_bounds(l, block), block)

    def test_scalar_sme_and_invalid_widths_are_excluded(self):
        for engine, lanes in (('scalar', 16), ('sme', 16), ('sve', 0), ('sve', -1), ('sve', True)):
            l, block = lowerer(lanes, engine), []
            l.emit(block, 'arm_predicate', 'vpred', l.const(block, 1024))
            self.assertEqual(tighten_loop_bounds(l, block), block)

    def test_constant_limits_and_intermediate_overflow(self):
        for value in (-1, 0, 15, 16, 2**63-1, 2**63):
            l, block = lowerer(), []
            l.emit(block, 'arm_predicate', 'vpred', l.const(block, value))
            result = tighten_loop_bounds(l, block)
            self.assertEqual(bool(result[-1].attrs.get('proven_full')), 16 <= value < 2**63)
        l, block = lowerer(), []
        a, b = l.const(block, 2**63-1), l.const(block, 16)
        overflow = l.emit(block, 'add', 'i64', a, b)
        recovered = l.emit(block, 'sub', 'i64', overflow, a)
        l.emit(block, 'arm_predicate', 'vpred', recovered)
        self.assertEqual(tighten_loop_bounds(l, block), block)

    def test_setup_facts_and_branch_effects_preserved(self):
        l, setup, branch = lowerer(), [], []
        size = l.const(setup, 16)
        mask = l.emit(branch, 'arm_predicate', 'vpred', size)
        branch.append(Instruction('effect', args=(mask,)))
        condition = l.value('bool')
        body = [Instruction('if', args=(condition,), body=branch)]
        snapshot = deepcopy((setup, body))
        result = tighten_loop_bounds(l, body, setup)
        self.assertEqual(result[0].body[0], replace(branch[0], attrs={'proven_full': True}))
        self.assertEqual(result[0].body[1:], branch[1:])
        self.assertEqual(result[0].args, (condition,))
        self.assertEqual((setup, body), snapshot)

    def test_value_producing_regions_are_opaque(self):
        l, inner = lowerer(), []
        l.emit(inner, 'arm_predicate', 'vpred', l.const(inner, 16))
        body = [Instruction('reduce', result=l.value('f32'), body=inner)]
        self.assertEqual(tighten_loop_bounds(l, body), body)

    def test_llvm_consumes_proof_and_c_reuses_extents_with_legacy_replay(self):
        from aks import Target
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        a, x = input_tensor('a', (256, 4096)), input_tensor('x', (256, 1))
        program = lower_sve(Kernel('proof_emit', a.T @ x),
            Schedule(matrix_engine='sve', tile=(4, 64, 1), math_mode='fast'),
            Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))
        snapshot = deepcopy((program.body, program.setup, program.schedule,
                             program.workspace_bytes, program.workspace_plan))
        kernel_snapshot = program.kernel.to_dict()
        count = 0
        def transform(block, full):
            nonlocal count
            result = []
            for ins in block:
                attrs = dict(ins.attrs)
                marked = attrs.pop('proven_full', False)
                count += bool(marked)
                result.append(replace(ins, attrs=attrs, body=transform(ins.body, full),
                    op='arm_full_predicate' if marked and full else ins.op,
                    args=() if marked and full else ins.args))
            return result
        original = replace(program, body=transform(program.body, False))
        normalized = replace(program, body=transform(program.body, True))
        self.assertGreater(count, 0)
        legacy = VectorCEmitter()
        legacy._legacy_predicate_extents = True
        self.assertEqual(legacy.emit(program), VectorCEmitter().emit(original))
        self.assertNotEqual(VectorCEmitter().emit(program), legacy.emit(program))
        self.assertEqual(VectorLLVMEmitter().emit(program), VectorLLVMEmitter().emit(normalized))
        self.assertNotEqual(VectorLLVMEmitter().emit(program), VectorLLVMEmitter().emit(original))
        self.assertEqual((program.body, program.setup, program.schedule,
                          program.workspace_bytes, program.workspace_plan), snapshot)
        self.assertEqual(program.kernel.to_dict(), kernel_snapshot)

    def test_c_extent_reuse_preserves_scope_unknown_masks_and_input(self):
        from aks.arm_codegen import _reuse_full_predicate_extents
        from aks.lowering import Value
        first, second = Value('first', 'i64'), Value('second', 'i64')
        def mask(name, extent, proven):
            return Instruction('arm_predicate', result=Value(name, 'vpred'),
                               args=(extent,), attrs={'proven_full': proven})
        a, b = mask('a', first, True), mask('b', second, True)
        unknown = mask('tail', Value('dynamic', 'i64'), False)
        nested = Instruction('if', args=(Value('condition', 'bool'),), body=[b])
        items = [a, unknown, nested, b]
        snapshot = deepcopy(items)
        result = _reuse_full_predicate_extents(items)
        self.assertEqual(items, snapshot)
        self.assertEqual(result[:3], items[:3])
        self.assertEqual(result[-1].args, (first,))
        self.assertEqual(_reuse_full_predicate_extents(result), result)
        self.assertEqual(_reuse_full_predicate_extents([unknown, b]), [unknown, b])
        self.assertEqual(_reuse_full_predicate_extents(nested.body), [b])


if __name__ == '__main__':
    unittest.main()
