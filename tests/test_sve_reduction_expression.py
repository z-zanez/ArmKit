"""Cross-expression reduction fusion preserves dependencies and value order."""

from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.sve_reduction_group import expression_reduction_groups, reduction_groups
from test_sve_axis_reduction import TARGET, SCHEDULE, exact_equal, instructions, values


@contextmanager
def preceding_groups():
    with patch('aks.sve_reduction_group.expression_reduction_groups', return_value=None):
        yield


def moments(shape, dtype='f32', axis=-1, kind='moments'):
    x = input_tensor('x', shape, dtype)
    source = x.exp() if kind == 'exp' else x.cumsum(0) if kind == 'scan' else x
    total, square = source.sum(axis, True, order='ordered'), (source * source).sum(axis, True, order='ordered')
    if kind == 'normalize':
        result = (source - total / shape[axis]) / (square / shape[axis] + 0.125).sqrt()
    else:
        result = total, square, source.max(axis, True)
    return Kernel('expression_reductions', result)


def source_moments(x):
    total = x.sum(axis=1, keepdims=True, order='ordered')
    square = (x * x).sum(axis=1, keepdims=True, order='ordered')
    return total, square


class ExpressionReductionTests(unittest.TestCase):
    def test_moments_emit_once_per_source_vector(self):
        from llvmlite import binding
        for bits in (128, 384, 512, 2048):
            target = replace(TARGET, sve_bits=bits)
            schedule = replace(SCHEDULE, tile=(2, bits // 16, 1))
            for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
                for shape, axis in (((3, 17), 0), ((3, 17), 1), ((2, 3, 17), 1), ((2, 0, 17), 1)):
                    with self.subTest(bits=bits, dtype=dtype, shape=shape, axis=axis):
                        kernel = moments(shape, dtype, axis)
                        program = lower_sve(kernel, schedule, target)
                        VectorCEmitter().emit(program)
                        binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
                        guarded = (program.workspace_plan or {}).get('policy') == 'exclusive-private-programs'
                        body = program.body[-1].body if guarded else program.body
                        groups = [i for i in instructions(body)
                                  if i.op == 'reduce_group' and len(i.attrs['accs']) == 3]
                        self.assertEqual(len(groups), 1)
                        loads = [i for i in instructions(groups[0].body)
                                 if i.op in {'arm_packed_load', 'arm_half_load', 'arm_integer_load'}]
                        self.assertEqual(len(loads), 2 if axis == len(shape) - 1 and dtype[0] != 'i' and dtype != 'u8' else 1)
                        if guarded:
                            alternatives = [i for i in instructions(program.body[-2].body) if i.op == 'reduce_group']
                            self.assertTrue(alternatives)
                            for group in alternatives:
                                self.assertEqual(len(group.attrs['accs']), 3)
                                self.assertEqual(sum(i.op == 'arm_gather' for i in instructions(group.body)), 1)

    def test_dependencies_maps_and_effects_are_barriers(self):
        from aks.ir import Tensor
        x, y = input_tensor('x', (7, 7), 'f32'), input_tensor('y', (7, 7), 'f32')
        total = x.sum(1, True)
        dependent = (x + total).sum(1, True)
        for kernel in (Kernel('dependent', (total, dependent)),
                       Kernel('different_inputs', (x.sum(1), y.sum(1))),
                       Kernel('different_maps', (x.sum(1), x.T.sum(1)))):
            materialized = {n: (0, 'f32') for n in kernel.nodes if n.op in {'sum', 'max', 'min'}}
            self.assertIsNone(expression_reduction_groups(kernel.nodes, materialized))
        square = (x * x).sum(1, True)
        effect = Tensor('assertion', x.type, (x,))
        self.assertIsNone(expression_reduction_groups((total, effect, square), {}))
        exp = x.exp()
        self.assertIsNone(expression_reduction_groups((total, exp, square), {}, (exp,)))
        self.assertIsNone(expression_reduction_groups((total, square), {}, (total,)))

    def test_four_accumulator_bound_and_unchanged_controls(self):
        from test_sve_reduction_group import graph
        x = input_tensor('x', (7, 33), 'f32')
        kernel = Kernel('bounded_expressions', tuple((x * index).sum(1) for index in range(1, 7)))
        groups = reduction_groups(kernel.nodes, {})
        self.assertEqual(sorted(len(g) for g in groups if len(g) > 1), [2, 4])
        for kernel in (graph((3, 7, 17), axis=1), graph((7, 33), axis=0),
                       graph((7, 33), 'i32', axis=1), Kernel('single', (x*x).sum(1))):
            new = lower_sve(kernel, SCHEDULE, TARGET)
            with preceding_groups():
                old = lower_sve(kernel, SCHEDULE, TARGET)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(new), emitter().emit(old))

    def test_normalization_and_materialized_sources_share_traversal(self):
        for kind in ('normalize', 'scan', 'exp'):
            kernel = moments((3, 7, 17), axis=1, kind=kind)
            program = lower_sve(kernel, SCHEDULE, TARGET)
            groups = [i for i in instructions(program.body) if i.op == 'reduce_group']
            self.assertEqual(len(groups), 1)
            self.assertEqual(len(groups[0].attrs['accs']), 2 if kind == 'normalize' else 3)

    def test_source_complexity_budget_preserves_fallback(self):
        x = input_tensor('x', (7, 33), 'f32')
        expression = x
        for _ in range(40):
            expression = expression + 1
        kernel = Kernel('large_source', (x.sum(1), expression.sum(1)))
        self.assertIsNone(expression_reduction_groups(kernel.nodes, {}))
        same = Kernel('same_large_source', (expression.sum(1), expression.max(1)))
        self.assertTrue(any(len(group) == 2 for group in reduction_groups(same.nodes, {})))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled SVE execution')
class NativeExpressionReductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks import Target
        from aks.runtime import Compiler
        cls.compiler = Compiler()
        cls.schedule = replace(SCHEDULE, tile=(2, Target.host().sve_bits // 16, 1))

    def check(self, kernel, array):
        for backend in ('c', 'llvm'):
            exe = self.compiler.build(kernel, backend=backend, schedule=self.schedule)
            with preceding_groups():
                old = self.compiler.build(kernel, backend=backend, schedule=self.schedule)
            for view in (array, array[..., ::-1], np.asfortranarray(array)):
                with np.errstate(all='ignore'):
                    expected = old(x=view)
                    actual = exe(x=view)
                    reference = kernel.interpret(x=view)
                for got, before, wanted in zip(actual, expected, reference):
                    exact_equal(got, before)
                    if any(n.op in {'exp', 'sqrt', 'div'} for n in kernel.nodes):
                        np.testing.assert_allclose(got, wanted, rtol=4e-6, atol=2e-6)
                    else:
                        exact_equal(got, wanted)

    def test_types_axes_tails_and_empty(self):
        for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
            for shape, axis in (((7, 33), 0), ((7, 33), 1), ((3, 7, 17), 1), ((3, 0, 17), 1)):
                kernel = moments(shape, dtype, axis)
                self.check(kernel, values(kernel))

    def test_special_values_expressions_and_normalization(self):
        for kind in ('scan', 'exp', 'normalize'):
            for axis in (1, 2):
                kernel = moments((3, 7, 17), axis=axis, kind=kind)
                self.check(kernel, values(kernel) / 8)
        kernel = moments((3, 9, 17), axis=1)
        data = np.resize(np.array([1e20, 1, -1e20, -0., 0., np.inf, -np.inf, np.nan, 3], 'f4'), (3, 9, 17))
        self.check(kernel, data)

    def test_loop_and_conditional_dependencies(self):
        from aks import cond, for_loop
        x = input_tensor('x', (7, 33), 'f32')
        def update(state):
            return state * .5 + (state.sum(1, True, order='ordered') + (state*state).sum(1, True, order='ordered')) * .001
        for count in (0, 1, 3):
            kernel = Kernel('moment_loop', for_loop(count, x, lambda i, s: update(s)))
            self.check(kernel, values(kernel) / 8)
        kernel = Kernel('moment_branch', cond(x[0, 0] > 0, update, lambda s: s, captures=(x,)))
        for sign in (-1, 1):
            data = values(kernel) / 8
            data[0, 0] = sign
            self.check(kernel, data)
        total = x.sum(1, True, order='ordered')
        kernel = Kernel('dependent_moment', (total, (x - total / 33).sum(1, True, order='ordered')))
        self.check(kernel, values(kernel))

    def test_source_jit_replay_guards_and_deployment(self):
        from aks import jit, OperatorBundle, Target
        from aks.runtime import Compiler
        for backend in ('c', 'llvm'):
            function = jit(source_moments, compiler=self.compiler, target=Target.host(), backend=backend,
                           schedule=self.schedule)
            array = np.arange(231, dtype='f4').reshape(7, 33) / 256
            compiled = function.compile(array)
            prepared = compiled.prepare(array)
            for _ in range(2):
                expected = moments(array.shape, axis=1).interpret(x=array)[:2]
                for actual, wanted in zip(prepared(), expected):
                    exact_equal(actual, wanted)
                array *= .5
            with tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / 'bundle'
                compiled.export(destination)
                with patch.object(Compiler, 'build', side_effect=AssertionError('deployment compiled')):
                    loaded = OperatorBundle(destination).load()
                    for actual, wanted in zip(loaded(**dict(zip(compiled.input_names, (array,)))),
                                              moments(array.shape, axis=1).interpret(x=array)[:2]):
                        exact_equal(actual, wanted)
