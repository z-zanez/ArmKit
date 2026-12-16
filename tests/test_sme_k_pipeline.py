from dataclasses import replace
import os
import unittest
from unittest.mock import patch

from aks import Schedule
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction, Value
from aks.sme_outline import stream_regions
from tests.test_packed_traversal import make_kernel, schedule_for, target


class PipelineTests(unittest.TestCase):
    def test_schedule_and_rejections(self):
        self.assertNotIn('k_pipeline', Schedule().to_dict())
        s = replace(schedule_for('bf16'), k_pipeline=True, threads=2)
        self.assertEqual(s, Schedule(**s.to_dict()))
        self.assertTrue(s.child_schedule().k_pipeline)
        for options in ({'k_pipeline': True}, {'matrix_engine': 'sme', 'k_pipeline': 1},
                        {'matrix_engine': 'sme', 'k_pipeline': True, 'reduction_unroll': 1, 'load_ahead': 1}):
            with self.assertRaises(ValueError): Schedule(**options)
        cached = replace(s, cache_block=(32, 128, 32))
        self.assertEqual(cached, Schedule(**cached.to_dict()))
        self.assertTrue(cached.child_schedule().k_pipeline)
        grouped = make_kernel(17, 65, 35, 'i8', True)
        with self.assertRaisesRegex(NotImplementedError, 'reduction_unroll'):
            lower_sme(grouped, replace(schedule_for('i8'), reduction_unroll=4), target())

    def test_trace_every_group_once_with_no_overread(self):
        from aks.sme_k_pipeline import pipeline
        class Lowerer:
            count = 0
            def value(self, dtype):
                self.count += 1
                return Value('v' + str(self.count), dtype)
            def const(self, body, value):
                result = self.value('i64')
                body.append(Instruction('constant', result=result, attrs={'value': value}))
                return result
            def binary(self, body, op, a, b):
                result = self.value('i64')
                body.append(Instruction(op, result=result, args=(a, b)))
                return result
        for groups in range(35):
            for unroll, ahead in ((1, 0), (2, 0), (4, 0), (8, 0),
                                  (2, 1), (4, 1), (8, 1), (4, 2), (8, 2)):
                l, block, loaded, computed = Lowerer(), [], [], []
                l.groups, l.schedule = groups, Schedule(matrix_engine='sme',
                    reduction_unroll=unroll, load_ahead=ahead)
                def load(body, group):
                    vectors = [l.value('vi8') for _ in range(4)]
                    for vector in vectors: body.append(Instruction('load', result=vector, args=(group,)))
                    return (vectors[:2], vectors[2:])
                def compute(body, values):
                    body.append(Instruction('arm_mopa_i8', args=tuple(values[0]) + tuple(values[1])))
                pipeline(l, block, load, compute, 'vi8', 2, 2)
                values = {}
                def evaluate(items):
                    for ins in items:
                        if ins.op == 'constant': values[ins.result] = ins.attrs['value']
                        elif ins.op in ('add', 'mul'):
                            a, b = (values[v] for v in ins.args)
                            values[ins.result] = a + b if ins.op == 'add' else a * b
                        elif ins.op == 'load':
                            group = values[ins.args[0]]
                            self.assertLess(group, groups)
                            loaded.append(group)
                            values[ins.result] = group
                        elif ins.op == 'arm_mopa_i8':
                            operands = [values[v] for v in ins.args]
                            self.assertEqual(operands, [operands[0]] * 4)
                            self.assertEqual(len(loaded) // 4, min(groups, operands[0] + max(1, ahead) + 1))
                            computed.append(operands[0])
                        else:
                            self.assertEqual(ins.op, 'reduce_group')
                            accs = ins.attrs['accs']
                            values.update(zip(accs, [values[v] for v in ins.attrs['initials']]))
                            for i in range(ins.attrs['extent']):
                                values[ins.attrs['iv']] = i
                                evaluate(ins.body)
                                values.update(zip(accs, [values[v] for v in ins.args]))
                            values.update(zip(ins.attrs['results'], [values[v] for v in accs]))
                evaluate(block)
                self.assertEqual(computed, list(range(groups)))
                self.assertEqual(loaded, [g for g in range(groups) for _ in range(4)])

    def test_emit_panels_outlines_and_tails(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for bits in (128, 512):
                lanes = bits // 32
                for k in (0, 1, 3, 35):
                    for options in ({}, {'panel_rows': 4 * lanes}, {'panel_columns': 4 * lanes},
                                    {'outline_tiles': True}):
                        s = replace(schedule_for(dtype, 4, lanes), tile=(lanes * 2, lanes * 2, 32),
                                    k_pipeline=True, reduction_unroll=4, workspace_reuse=True, **options)
                        p = lower_sme(make_kernel(17, 65, k, dtype), s, target(bits))
                        for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(p)

    def test_closed_loop_validation(self):
        p = lower_sme(make_kernel(17, 65, 35, 'bf16'),
                      replace(schedule_for('bf16'), k_pipeline=True, panel_rows=64), target())
        region = stream_regions(p)[0]
        def find(block):
            for ins in block:
                if ins.op == 'reduce_group': return ins
                found = find(ins.body)
                if found: return found
        loop = find(region.body)
        self.assertIsNotNone(loop)
        original = loop.attrs['initials']
        loop.attrs['initials'] = (Value('missing', original[0].dtype),) + original[1:]
        with self.assertRaisesRegex(ValueError, 'unbound'): stream_regions(p)
        loop.attrs['initials'] = original
        updates = loop.args
        loop.args = (Value('missing_update', updates[0].dtype),) + updates[1:]
        with self.assertRaisesRegex(ValueError, 'unbound'): stream_regions(p)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME')
class NativePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_packed_layout import PackedLayoutNativeTests
        PackedLayoutNativeTests.setUpClass.__func__(cls)
        cls.root = cls.root / 'k-pipeline'
        cls.root.mkdir(exist_ok=True)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_native_panel_contracts(self):
        from tests.test_sme_row_panel import NativeRowPanelTests
        build = self.compiler.build
        def pipelined(*args, **kwargs):
            kwargs['schedule'] = replace(kwargs['schedule'], k_pipeline=True, load_ahead=0)
            return build(*args, **kwargs)
        with patch.object(self.compiler, 'build', side_effect=pipelined):
            NativeRowPanelTests.test_types_tails_strides_and_row_epilogue(self)
            NativeRowPanelTests.test_bfloat_special_values_and_fpcr(self)
            NativeRowPanelTests.test_shared_preparation_and_aot_with_direct_rhs(self)


if __name__ == '__main__': unittest.main()
