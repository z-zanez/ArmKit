from dataclasses import replace
import os
import unittest
from unittest.mock import patch

from aks import Schedule
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Value
from aks.preparation import validate_preparations
from tests.test_packed_grid import instructions
from tests.test_packed_traversal import make_kernel, schedule_for, target


class GroupedExportTests(unittest.TestCase):
    def test_schedule_and_rejections(self):
        self.assertNotIn('za_export_rows', Schedule().to_dict())
        s = replace(schedule_for('bf16'), za_export_rows=2, threads=2)
        self.assertEqual(Schedule(**s.to_dict()), s)
        self.assertEqual(s.child_schedule().za_export_rows, 2)
        for options in ({'za_export_rows': 2}, {'matrix_engine': 'sme', 'za_export_rows': True},
                        {'matrix_engine': 'sme', 'za_export_rows': 8},
                        {'matrix_engine': 'sme', 'za_export_rows': 2, 'cache_block': (32, 32, 32)}):
            with self.assertRaises(ValueError): Schedule(**options)
        for dtype, grouped in (('f32', False), ('i8', True)):
            with self.assertRaisesRegex(NotImplementedError, 'za_export_rows'):
                lower_sme(make_kernel(17, 65, 35, dtype, grouped),
                          replace(schedule_for(dtype, paired=grouped), za_export_rows=2), target())

    def test_grouped_output_exact_row_coverage(self):
        from aks.sme_export import grouped_export
        from tests.test_sme_k_pipeline import PipelineTests
        # A scalar trace interprets the emitted control flow independently of codegen.
        from aks.arm import ArmVectorLowerer
        for count in range(18):
            for width in (2, 4):
                l = object.__new__(ArmVectorLowerer)
                l.counter = 0
                l.schedule = Schedule(matrix_engine='sme', za_export_rows=width)
                l.half, l.converted, l.n = False, None, 16
                l.global_row = lambda body, value: value
                l.global_column = lambda body, value: value
                l.column_extent = lambda body: l.const(body, 16)
                body = []
                start, active, col = l.const(body, 0), l.const(body, count), l.const(body, 0)
                grouped_export(l, body, [(start, active, None, None)], [(col, None, None, None)], [None])
                values, read_rows, write_rows = {}, [], []
                def val(value): return values[value] if isinstance(value, Value) else value
                def execute(block):
                    for ins in block:
                        if ins.op == 'constant': values[ins.result] = ins.attrs['value']
                        elif ins.op in ('add', 'sub', 'mul', 'idiv', 'lt'):
                            a, b = map(val, ins.args)
                            values[ins.result] = {'add': lambda: a + b, 'sub': lambda: a - b,
                                'mul': lambda: a * b, 'idiv': lambda: a // b, 'lt': lambda: a < b}[ins.op]()
                        elif ins.op == 'for':
                            self.assertFalse(ins.attrs['unroll'])
                            for i in range(val(ins.attrs['extent'])):
                                values[ins.attrs['iv']] = i
                                execute(ins.body)
                        elif ins.op == 'if':
                            if val(ins.args[0]): execute(ins.body)
                        elif ins.op == 'arm_za_read_i32':
                            row = val(ins.args[1])
                            self.assertLess(row, count)
                            self.assertNotIn('inactive_lanes', ins.attrs)
                            read_rows.append(row)
                            values[ins.result] = row
                        elif ins.op == 'arm_store_i32':
                            self.assertEqual(val(ins.args[1]), val(ins.args[2]) * 16)
                            write_rows.append(val(ins.args[2]))
                        else: self.fail(ins.op)
                execute(body)
                self.assertEqual(read_rows, list(range(count)))
                self.assertEqual(write_rows, list(range(count)))

    def test_emit_tails_panels_epilogues(self):
        for bits in (128, 512):
            lanes = bits // 32
            for dtype in ('i8', 'f16', 'bf16'):
                for width in (2, 4):
                    for options in ({}, {'panel_rows': lanes * 4}, {'panel_columns': lanes * 4},
                                    {'outline_tiles': True}):
                        s = replace(schedule_for(dtype, 4, lanes), tile=(lanes * 2, lanes * 2, 32),
                                    za_export_rows=width, **options)
                        p = lower_sme(make_kernel(lanes * 4 + 1, lanes * 4 + 1, 35, dtype, epilogue=True), s, target(bits))
                        validate_preparations(p)
                        for ins in instructions(p.body):
                            if ins.op.startswith('arm_za_read'): self.assertNotIn('inactive_lanes', ins.attrs)
                        for emitter in (ArmCEmitter, ArmLLVMEmitter):
                            source = emitter().emit(p)
                            self.assertNotIn('svundef_', source)
                            self.assertNotIn(' undef,', source)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME')
class NativeGroupedExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_packed_layout import PackedLayoutNativeTests
        PackedLayoutNativeTests.setUpClass.__func__(cls)
        cls.root = cls.root / 'grouped-export'
        cls.root.mkdir(exist_ok=True)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_native_panel_and_special_contracts(self):
        from tests.test_sme_row_panel import NativeRowPanelTests
        build = self.compiler.build
        def grouped(*args, **kwargs):
            kwargs['schedule'] = replace(kwargs['schedule'], za_export_rows=2)
            return build(*args, **kwargs)
        with patch.object(self.compiler, 'build', side_effect=grouped):
            NativeRowPanelTests.test_types_tails_strides_and_row_epilogue(self)
            NativeRowPanelTests.test_bfloat_special_values_and_fpcr(self)
            NativeRowPanelTests.test_shared_preparation_and_aot_with_direct_rhs(self)


if __name__ == '__main__': unittest.main()
