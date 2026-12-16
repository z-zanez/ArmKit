from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Schedule
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction, Value
from aks.sme_fp32_grid import ordered_unroll
from aks.preparation import validate_preparations
from tests.test_scan import instructions
from tests import test_fp32_grid as grids


class FP32UnrollTests(unittest.TestCase):
    def test_layout_selection_precedes_reduction(self):
        for packed in (False, True):
            for outline in (False, True):
                schedule = Schedule(matrix_engine='sme', tile=(32, 32, 7),
                    reduction_unroll=4, load_ahead=1, pack_rhs=packed, outline_tiles=outline)
                program = lower_sme(grids.make_kernel((33, 35, 17)), schedule, grids.target())
                validate_preparations(program)
                ops = list(instructions(program.body))
                constants = {i.result: i.attrs['value'] for i in ops if i.op == 'constant'}
                loads = [i for i in ops if i.op == 'arm_packed_load']
                self.assertTrue(loads)
                self.assertTrue(all(type(constants.get(i.args[3])) is bool for i in loads))
                loops = [i for i in ops if i.op == 'for' and
                         any(j.op == 'arm_mopa' for j in i.body)]
                self.assertEqual(len(loops), 2 if packed else 4)
                for loop in loops:
                    self.assertFalse(any(i.op in ('if', 'eq', 'select') for i in instructions(loop.body)))
                for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(program)

    def test_explicit_tuning_axis(self):
        from aks import fp32_gemm_candidates, schedule_candidates
        target = grids.target()
        base = fp32_gemm_candidates(target)[:1]
        candidates = schedule_candidates(base, axes={'tile': ((32, 32, 7),),
            'reduction_unroll': (2, 4), 'load_ahead': (0, 1)})
        self.assertEqual(len(candidates), 4)
        kernel = grids.make_kernel((17, 19, 35))
        for candidate in candidates:
            lower_sme(kernel, candidate.schedule, target)

    def test_exact_k_order_and_bounded_lookahead(self):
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
        for k in range(35):
            for factor in (2, 4, 8):
                for ahead in range(min(factor, 3)):
                    l, body, values, loaded, computed, pending = Lowerer(), [], {}, [], [], set()
                    l.schedule = Schedule(matrix_engine='sme', reduction_unroll=factor, load_ahead=ahead)
                    def load(body, group):
                        result = l.value('vf32')
                        body.append(Instruction('load', result=result, args=(group,)))
                        return result
                    def compute(body, operands):
                        body.append(Instruction('compute', args=(operands,)))
                    ordered_unroll(l, body, k, load, compute)
                    def evaluate(items):
                        for ins in items:
                            if ins.op == 'for':
                                for index in range(ins.attrs['extent']):
                                    values[ins.attrs['iv']] = index
                                    evaluate(ins.body)
                            elif ins.op == 'constant': values[ins.result] = ins.attrs['value']
                            elif ins.op in ('add', 'mul'):
                                a, b = (values[v] for v in ins.args)
                                values[ins.result] = a + b if ins.op == 'add' else a * b
                            elif ins.op == 'load':
                                group = values[ins.args[0]]
                                self.assertTrue(0 <= group < k)
                                loaded.append(group)
                                values[ins.result] = group
                                pending.add(group)
                                self.assertLessEqual(len(pending), ahead + 1)
                            else:
                                self.assertEqual(ins.op, 'compute')
                                group = values[ins.args[0]]
                                computed.append(group)
                                pending.remove(group)
                    evaluate(body)
                    self.assertEqual(loaded, list(range(k)))
                    self.assertEqual(computed, list(range(k)))
                    self.assertFalse(pending)

    def test_emitters_compositions_and_workspace(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for mr, nr in ((1, 4), (2, 2), (4, 1)):
                for k in (0, 1, 7, 17, 35):
                    kernel = grids.make_kernel((lanes + 1, lanes + 3, k), True)
                    base = Schedule(matrix_engine='sme', tile=(mr * lanes, nr * lanes, 7), pack_rhs=True)
                    old = lower_sme(kernel, base, grids.target(bits))
                    for factor, ahead in ((2, 0), (4, 1), (8, 2)):
                        candidate = lower_sme(kernel, replace(base, reduction_unroll=factor, load_ahead=ahead), grids.target(bits))
                        self.assertEqual(candidate.workspace_bytes, old.workspace_bytes)
                        for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(candidate)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME machine')
class FP32UnrollNativeTests(grids.NativeFP32GridTests):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from aks.runtime import Compiler
        cls.root = cls.root / 'unroll'
        cls.compiler = Compiler(cache_dir=cls.root / 'kernels')

    def setUp(self):
        original = self.compiler.build
        def build(*args, **kwargs):
            schedule = kwargs.get('schedule')
            if schedule is not None and schedule.tile[0] != self.lanes:
                kwargs['schedule'] = replace(schedule, reduction_unroll=4, load_ahead=1)
            return original(*args, **kwargs)
        self.redirect = patch.object(self.compiler, 'build', side_effect=build)
        self.redirect.start()
        self.addCleanup(self.redirect.stop)

    def test_one_row_factors_and_load_distances(self):
        kernel = grids.make_kernel((17, 19, 19))
        rng = np.random.default_rng(711)
        values = dict(a=rng.normal(size=(17, 19)).astype('f4'),
                      b=rng.normal(size=(19, 19)).astype('f4'))
        for backend in ('llvm', 'c'):
            base = Schedule(matrix_engine='sme', tile=(self.lanes, self.lanes * 4, 7), pack_rhs=True)
            expected = self.compiler.build(kernel, backend=backend, schedule=base)(**values)[0].copy()
            for factor, ahead in ((2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (8, 2)):
                exe = self.compiler.build(kernel, backend=backend,
                    schedule=replace(base, reduction_unroll=factor, load_ahead=ahead))
                actual = exe(**values)[0]
                np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))

    def test_repeated_calls_switch_operand_layouts(self):
        m, n, k = 33, 35, 17
        kernel = grids.make_kernel((m, n, k))
        rng = np.random.default_rng(1911)
        def layouts(shape):
            data = rng.integers(-4, 5, shape).astype('f4')
            return (data.copy(order='C'), data.copy(order='F'),
                    np.repeat(np.repeat(data, 2, axis=0), 2, axis=1)[::-2, ::-2])
        left, right = layouts((m, k)), layouts((k, n))
        for backend in ('llvm', 'c'):
            for packed in (False, True):
                schedule = Schedule(matrix_engine='sme', tile=(2 * self.lanes, 2 * self.lanes, 7),
                    pack_rhs=packed, outline_tiles=True, packing_order='panel-split')
                exe = self.compiler.build(kernel, backend=backend, schedule=schedule)
                scratch = np.full(exe.workspace_bytes + 128, 165, 'u1')
                owner = np.full(m * n + 32, 12345, 'f4')
                out = owner[16:-16].reshape(m, n)
                for a in left:
                    for b in right:
                        for delta in (1, -1):
                            a += delta
                            expected = kernel.interpret(a=a, b=b)[0]
                            exe(a=a, b=b, outputs=(out,), workspace=scratch[64:-64])
                            np.testing.assert_array_equal(out, expected)
                            for guard in (owner[:16], owner[-16:]): np.testing.assert_array_equal(guard, 12345)
                            for guard in (scratch[:64], scratch[-64:]): np.testing.assert_array_equal(guard, 165)


if __name__ == '__main__': unittest.main()
