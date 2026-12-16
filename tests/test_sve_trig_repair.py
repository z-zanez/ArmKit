"""Legality, backend boundaries and unchanged scalar fallback for grouped repair."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter, ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction, Value
from aks.sve_trig_repair import match_group


def walk(nodes):
    for node in nodes:
        yield node
        yield from walk(node.body)


def program(bits=512, operation='sin', group=4):
    target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
    x = input_tensor('x', (bits // 2 + 3,))
    schedule = Schedule(matrix_engine='sve', tile=(1, group * bits // 32, 1),
                        vector_loop='split-full')
    return lower_sve(Kernel('repair', getattr(x, operation)()), schedule, target)


class TrigRepairTests(TestCase):
    def test_sources_all_widths(self):
        import llvmlite.binding as llvm
        for bits in (128, 256, 512, 2048):
            for op in ('sin', 'cos'):
                lowered = program(bits, op)
                matches = [n for n in walk(lowered.body) if match_group(n, bits // 32)]
                self.assertTrue(matches)
                c = VectorCEmitter().emit(lowered)
                ir = VectorLLVMEmitter().emit(lowered)
                self.assertIn('noinline, aarch64_sve_pcs', c)
                self.assertIn('svcompact_f32', c)
                self.assertIn('svcompact_u32', c)
                self.assertIn('define internal aarch64_sve_vector_pcs void @aks_scalar_group_', ir)
                self.assertIn('@llvm.stackrestore', ir)
                llvm.parse_assembly(ir).verify()
                self.assertNotIn('aks_group_repair_', c + ir)
                self.assertEqual(c, VectorCEmitter().emit(lowered))
                self.assertEqual(ir, VectorLLVMEmitter().emit(lowered))

    def test_unchanged_non_grouped_and_non_trig(self):
        for op, width in (('sin', 1), ('cos', 1), ('exp', 4), ('log', 4), ('tanh', 4)):
            lowered = program(operation=op, group=width)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                actual = emitter().emit(lowered)
                with patch('aks.sve_trig_repair.match_group', return_value=None):
                    self.assertEqual(actual, emitter().emit(lowered))

    def test_non_trig_preserves_original_block_analysis(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(1, 64, 1))
        for size in (63, 127, 257, 1024):
            x, y = input_tensor('x', (size,)), input_tensor('y', (size,))
            for output, mode in (((x*y).sum(order='reassociated'), 'strict'),
                                 ((x*y).sum(order='reassociated'), 'fast'),
                                 (x.abs().sum(order='reassociated'), 'strict'),
                                 (x*.25+y, 'strict'), (x.exp(), 'strict')):
                lowered = lower_sve(Kernel('unchanged_blocks', output), replace(schedule, math_mode=mode), target)
                for emitter, original in ((VectorCEmitter, ArmCEmitter), (VectorLLVMEmitter, ArmLLVMEmitter)):
                    actual = emitter().emit(lowered)
                    with patch.object(emitter, 'block', original.block):
                        self.assertEqual(actual, emitter().emit(lowered))

    def test_unknown_vector_length_keeps_existing_lowering(self):
        lowered = replace(program(operation='exp'), sve_bits=None)
        for emitter, original in ((VectorCEmitter, ArmCEmitter), (VectorLLVMEmitter, ArmLLVMEmitter)):
            actual = emitter().emit(lowered)
            with patch.object(emitter, 'block', original.block):
                self.assertEqual(actual, emitter().emit(lowered))

    def test_reject_effects_dependency_and_wrong_repair(self):
        lowered = program()
        original = next(n for n in walk(lowered.body) if match_group(n, 16))
        changed = deepcopy(original)
        changed.body.insert(0, Instruction('load', Value('test_load', 'vf32')))
        self.assertIsNone(match_group(changed, 16))
        changed = deepcopy(original)
        changed.body.append(Instruction('atomic_add'))
        self.assertIsNone(match_group(changed, 16))
        changed = deepcopy(original)
        first = next(i for i, n in enumerate(changed.body) if n.op == 'if_value')
        changed.body.insert(first + 1, Instruction('arm_abs', Value('test_use', 'vf32'),
                                                 (changed.body[first].result,)))
        self.assertIsNone(match_group(changed, 16))
        changed = deepcopy(original)
        repair = next(n for n in walk(changed.body) if n.op == 'reduce')
        repair.attrs['extent'] += 1
        self.assertIsNone(match_group(changed, 16))
        changed = deepcopy(original)
        scalar = next(n for n in walk(changed.body) if n.op == 'sin')
        scalar.op = 'exp'
        self.assertIsNone(match_group(changed, 16))
        changed = deepcopy(original)
        changed.attrs['math_group'] = 'cos-repair'
        self.assertIsNone(match_group(changed, 16))
