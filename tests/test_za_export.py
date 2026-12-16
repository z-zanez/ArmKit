from copy import deepcopy
from dataclasses import replace
import unittest

from aks import Kernel, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Value
from tests.test_packed_grid import instructions
from tests.test_packed_traversal import make_kernel, schedule_for
from tests.test_tile_group import target


class ZAExportTests(unittest.TestCase):
    def programs(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for dtype, grouped, paired in (('f32', False, False), ('i8', False, False),
                    ('f16', False, False), ('bf16', False, False), ('i8', True, False), ('i8', True, True)):
                kernel = make_kernel(lanes + 1, lanes * 3 + 1, 35, dtype, grouped, True)
                for grid in (False, True):
                    if grid and (dtype == 'f32' or grouped): continue
                    schedule = schedule_for(dtype, 2 if paired else 4, lanes, paired)
                    if grid: schedule = replace(schedule, tile=(2 * lanes, 2 * lanes, 32), reduction_unroll=2, load_ahead=1)
                    for order in ('row-major', 'column-major'):
                        yield lower_sme(kernel, replace(schedule, tile_order=order, tile_group=(2, 3)), target(bits))

    def check_consumers(self, program):
        tainted, reads = {}, 0
        permitted = {'arm_i32_to_f32', 'arm_add', 'arm_sub', 'arm_mul', 'arm_div',
                     'arm_sqrt', 'arm_abs', 'arm_lt', 'arm_gt', 'arm_select'}
        for ins in instructions(program.body):
            if ins.op in ('arm_za_read', 'arm_za_read_i32'):
                self.assertNotIn('inactive_lanes', ins.attrs)
                tainted[ins.result.name] = ins.args[0]
                reads += 1
                continue
            dependencies = {tainted[arg.name] for arg in ins.args if isinstance(arg, Value) and arg.name in tainted}
            if not dependencies: continue
            self.assertEqual(len(dependencies), 1)
            predicate = next(iter(dependencies))
            if ins.op in ('arm_store', 'arm_store_i32', 'arm_workspace_store'):
                self.assertEqual(ins.args[0], predicate)
            else:
                self.assertIn(ins.op, permitted, 'inactive lanes escaped lane-wise epilogue')
                self.assertEqual(ins.args[0], predicate)
                tainted[ins.result.name] = predicate
        self.assertGreater(reads, 0)

    def test_inactive_lanes_do_not_escape(self):
        for program in self.programs(): self.check_consumers(program)
        a, b = input_tensor('a', (17, 35), 'i8'), input_tensor('b', (35, 65), 'i8')
        value = ((a @ b).cast('f32') * input_tensor('scale', (65,)) + 1).relu()
        self.check_consumers(lower_sme(Kernel('za_epilogue', value), schedule_for('i8'), target()))

    def test_zero_default_and_explicit_undefined_merge(self):
        for program in self.programs():
            c, llvm = ArmCEmitter().emit(program), ArmLLVMEmitter().emit(program)
            self.assertNotIn('svundef_', c)
            calls = [line for line in llvm.splitlines() if 'call' in line and 'sme.read.horiz' in line]
            self.assertTrue(calls)
            self.assertTrue(all(' zeroinitializer,' in line for line in calls))
            reference = deepcopy(program)
            for ins in instructions(reference.body):
                if ins.op in ('arm_za_read', 'arm_za_read_i32'): ins.attrs['inactive_lanes'] = 'unused'
            self.assertIn('svundef_', ArmCEmitter().emit(reference))
            calls = [line for line in ArmLLVMEmitter().emit(reference).splitlines()
                     if 'call' in line and 'sme.read.horiz' in line]
            self.assertTrue(all(' undef,' in line for line in calls))


if __name__ == '__main__': unittest.main()
