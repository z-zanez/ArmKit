"""Shared scans keep numerical order, lazy boundaries and single paths intact."""

from contextlib import contextmanager
from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.sve_reduction_group import reduction_groups
from test_sve_axis_reduction import TARGET, SCHEDULE, exact_equal, instructions, values


@contextmanager
def separate_reductions():
    with patch('aks.sve_reduction_group.reduction_groups',
               side_effect=lambda nodes, *args: tuple((n,) for n in nodes)):
        yield


def graph(shape, dtype='f32', axis=-1, kind='input', mixed_keepdims=False):
    x = input_tensor('x', shape, dtype)
    source = x.cumsum(0) if kind == 'scan' else x.exp() if kind == 'exp' else x
    return Kernel('shared_reductions', tuple(getattr(source, op)(axis, mixed_keepdims and index == 1,
                                           **({'order': 'ordered'} if op == 'sum' else {}))
                                           for index, op in enumerate(('sum', 'max', 'min'))))


def region_graphs():
    from aks import cond, for_loop
    x = input_tensor('x', (7, 33), 'f32')
    def update(state):
        return state * 0.5 + (state.sum(1, True, order='ordered') + state.max(1, True)) * 0.01
    return (Kernel('shared_loop', for_loop(3, x, lambda i, s: update(s))),
            Kernel('shared_branch', cond(x[0, 0] > 0, update, lambda s: s, captures=(x,))))


class ReductionGroupTests(unittest.TestCase):
    def test_both_emitters_across_types_axes_tails_and_empty(self):
        from llvmlite import binding
        for bits in (128, 384, 512, 2048):
            target = replace(TARGET, sve_bits=bits)
            schedule = replace(SCHEDULE, tile=(2, bits // 16, 1))
            for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
                for shape, axis in (((3, 17), 0), ((3, 17), 1), ((2, 3, 17), 0),
                                    ((2, 3, 17), 1), ((2, 3, 17), 2), ((2, 0, 17), 1), ((0, 3, 17), 1)):
                    with self.subTest(bits=bits, dtype=dtype, shape=shape, axis=axis):
                        kernel = graph(shape, dtype, axis, mixed_keepdims=True)
                        program = lower_sve(kernel, schedule, target)
                        VectorCEmitter().emit(program)
                        binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
                        if np.prod(kernel.outputs[0].shape):
                            self.assertTrue(any(i.op == 'reduce_group' and len(i.attrs['accs']) == 3
                                                for i in instructions(program.body)))

    def test_scan_and_expression_have_one_source_evaluation(self):
        for kind, opcode in (('scan', 'arm_workspace_load'), ('exp', 'arm_packed_load')):
            kernel = graph((3, 17, 35), axis=1, kind=kind)
            program = lower_sve(kernel, SCHEDULE, TARGET)
            groups = [i for i in instructions(program.body) if i.op == 'reduce_group' and len(i.attrs['accs']) == 3]
            self.assertEqual(len(groups), 1)
            self.assertEqual(sum(i.op == opcode for i in instructions(groups[0].body)), 1)
            with separate_reductions():
                old = lower_sve(kernel, SCHEDULE, TARGET)
            self.assertLessEqual(program.workspace_bytes, old.workspace_bytes)

    def test_planner_boundaries_and_budget(self):
        from aks.ir import Tensor
        x = input_tensor('x', (7, 33), 'f32')
        reductions = tuple(getattr(x, op)(1, keep) for keep in (False, True) for op in ('sum', 'max', 'min'))
        self.assertEqual(tuple(map(len, reduction_groups(reductions, {}))), (4, 2))
        self.assertEqual(tuple(map(len, reduction_groups(reductions[:3], {}, (reductions[1],)))), (1, 1, 1))
        nodes = (reductions[0], x + 1, reductions[1])
        self.assertEqual(tuple(map(len, reduction_groups(nodes, {}))), (2, 1))
        checked = Tensor('assertion', x.type, (x,))
        self.assertTrue(all(len(g) == 1 for g in reduction_groups((reductions[0], checked, reductions[1]), {})))
        reassociated = x.sum(1, order='reassociated')
        self.assertEqual(tuple(map(len, reduction_groups((reductions[0], reassociated), {}))), (2,))
        unsafe = Tensor('after', x.type, (x, x))
        self.assertTrue(all(len(g) == 1 for g in reduction_groups((unsafe.sum(1), unsafe.max(1)), {})))
        stable = x.cumsum(0)
        self.assertEqual(len(reduction_groups((stable.sum(1), stable.max(1)), {stable: (0, 'f32')})[0]), 2)

    def test_single_sources_unchanged(self):
        x = input_tensor('x', (3, 17), 'f32')
        for outputs in ((x.sum(1, order='ordered'),), (x.sum(1, order='reassociated'),)):
            kernel = Kernel('unchanged_reduction', outputs)
            new = lower_sve(kernel, SCHEDULE, TARGET)
            with separate_reductions():
                old = lower_sve(kernel, SCHEDULE, TARGET)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(new), emitter().emit(old))

    def test_group_stays_inside_control_regions(self):
        from llvmlite import binding
        for kernel in region_graphs():
            program = lower_sve(kernel, SCHEDULE, TARGET)
            binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
            found = []
            def visit(body, ancestors=()):
                for instruction in body:
                    if instruction.op == 'reduce_group' and len(instruction.attrs['accs']) == 2:
                        found.append(ancestors)
                    visit(instruction.body, ancestors + (instruction.op,))
            visit(program.body)
            self.assertTrue(found)
            self.assertTrue(all(any(op in {'for', 'if', 'if_values'} for op in parents) for parents in found))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled SVE execution')
class NativeReductionGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks import Target
        from aks.runtime import Compiler
        cls.compiler = Compiler()
        cls.schedule = replace(SCHEDULE, tile=(2, Target.host().sve_bits // 16, 1))

    def check(self, kernel, array):
        for backend in ('c', 'llvm'):
            exe = self.compiler.build(kernel, backend=backend, schedule=self.schedule)
            with separate_reductions():
                old = self.compiler.build(kernel, backend=backend, schedule=self.schedule)
            for view in (array, array[..., ::-1], np.asfortranarray(array)):
                expected = old(x=view)
                actual = exe(x=view)
                for result, reference in zip(actual, expected):
                    exact_equal(result, reference)
                # The preceding compiled path is checked against the DSL oracle too.
                for result, reference in zip(actual, kernel.interpret(x=view)):
                    if any(n.op == 'exp' for n in kernel.nodes):
                        np.testing.assert_allclose(result, reference, rtol=3e-6, atol=2e-6)
                    else:
                        exact_equal(result, reference)

    def test_types_layouts_axes_and_keepdims(self):
        for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
            for shape, axis in (((7, 33), 0), ((7, 33), 1), ((3, 7, 17), 1), ((3, 7, 17), 2)):
                kernel = graph(shape, dtype, axis, mixed_keepdims=True)
                self.check(kernel, values(kernel))

    def test_empty_unit_and_special_values(self):
        for shape, axis in (((3, 0, 17), 1), ((0, 3, 17), 1), ((3, 1, 17), 1), ((2, 3, 5, 7), 2)):
            for dtype in ('f32', 'i32'):
                kernel = graph(shape, dtype, axis)
                self.check(kernel, values(kernel))
        kernel = graph((3, 9, 17), axis=1)
        data = np.resize(np.array([1e20, 1, -1e20, -0., 0., np.inf, -np.inf, np.nan, 3], 'f4'), (3, 9, 17))
        with np.errstate(invalid='ignore'):
            self.check(kernel, data)

    def test_materialized_expression_and_consumer(self):
        for kind in ('scan', 'exp'):
            for axis in (1, 2):
                kernel = graph((3, 7, 17), axis=axis, kind=kind)
                self.check(kernel, values(kernel) / 8)
        x = input_tensor('x', (7, 33), 'f32')
        low, high = x.min(1, True), x.max(1, True)
        kernel = Kernel('range_normalization', ((x - low) / (high - low + 0.001),))
        self.check(kernel, values(kernel))

    def test_control_regions_and_four_accumulators(self):
        for kernel in region_graphs():
            data = values(kernel)
            for sign in (-1, 1):
                data[0, 0] = sign
                self.check(kernel, data)
        x = input_tensor('x', (7, 33), 'f32')
        kernel = Kernel('bounded_group', tuple(getattr(x, op)(1, keep, **({'order':'ordered'} if op == 'sum' else {})) for keep in (False, True)
                                              for op in ('sum', 'max', 'min')))
        self.check(kernel, values(kernel))
