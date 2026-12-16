from copy import deepcopy
import re
import unittest

from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from tests.test_packed_grid import instructions
from tests import test_za_export


class ZAWritebackTests(unittest.TestCase):
    def test_nested_loop_metadata_is_distinct(self):
        from aks import Kernel, input_tensor
        from aks.codegen import LLVMEmitter
        from aks.lowering import Instruction, Value, lower
        program = lower(Kernel('nested_hints', input_tensor('a', (3,)) + 1))
        for ins in instructions(program.body):
            if ins.op == 'for': ins.attrs['unroll'] = False
        for name in ('outer_row', 'outer_group'):
            program.body = [Instruction('for', attrs={'iv': Value(name, 'i64'),
                'extent': 2, 'unroll': False}, body=program.body)]
        llvm = LLVMEmitter().emit(program)
        refs = re.findall(r', !llvm.loop !(\d+)', llvm)
        self.assertEqual(len(refs), 3)
        self.assertEqual(len(set(refs)), 3)

    def test_only_export_loops_are_marked(self):
        for program in test_za_export.ZAExportTests().programs():
            marked = []
            for ins in instructions(program.setup + program.body):
                if ins.attrs.get('unroll') is not False:
                    continue
                marked.append(ins)
                self.assertEqual(ins.op, 'for')
                body = list(instructions(ins.body))
                self.assertTrue(any(i.op in ('arm_za_read', 'arm_za_read_i32') for i in body))
                self.assertFalse(any(i.op.startswith('arm_mopa') for i in body))
                self.assertFalse(any(i.op == 'for' for i in body))
                for read in body:
                    if read.op in ('arm_za_read', 'arm_za_read_i32'):
                        self.assertEqual(read.args[1], ins.attrs['iv'])
                        self.assertNotIn('inactive_lanes', read.attrs)
            self.assertTrue(marked)

    def test_both_emitters_and_metadata_identity(self):
        for program in test_za_export.ZAExportTests().programs():
            count = sum(i.attrs.get('unroll') is False for i in instructions(program.body))
            c = ArmCEmitter().emit(program)
            self.assertEqual(c.count('#pragma clang loop unroll(disable)'), count)
            self.assertEqual(c.count('#pragma GCC unroll 1'), count)
            emitter = ArmLLVMEmitter()
            llvm = emitter.emit(program)
            self.assertEqual(emitter.emit(program), llvm)
            refs = re.findall(r', !llvm.loop !(\d+)', llvm)
            nodes = re.findall(r'^!(\d+) = distinct !\{!(\d+), !\{!"llvm.loop.unroll.disable"\}\}', llvm, re.M)
            self.assertEqual(len(refs), count)
            self.assertEqual(len(set(refs)), count)
            self.assertEqual({(n, n) for n in refs}, set(nodes))

    def test_unmarked_loops_keep_old_emission(self):
        for program in test_za_export.ZAExportTests().programs():
            old = deepcopy(program)
            for ins in instructions(old.body):
                ins.attrs.pop('unroll', None)
            self.assertNotIn('#pragma', ArmCEmitter().emit(old))
            self.assertNotIn('!llvm.loop', ArmLLVMEmitter().emit(old))
            self.assertEqual(program.setup, old.setup)
            self.assertEqual(program.workspace_bytes, old.workspace_bytes)


if __name__ == '__main__': unittest.main()
