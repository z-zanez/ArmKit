"""FMA participates in ordinary packing fusion and column-oriented ZA export."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, fma, input_tensor, jit, kernel, plan_composition
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from test_auto_schedule import TARGET, offline_compiler


@kernel
def fused_source(a, b, x, y):
    return a.fma(.5, x) @ b.fma(.25, y)


def graph(dtype='f32', shape=(17, 35, 19), epilogue=False):
    m, n, k = shape
    a, b = input_tensor('a', (m, k)), input_tensor('b', (k, n))
    x, y = input_tensor('x', (k,)), input_tensor('y', (n,))
    left, right = a.fma(.5, x), b.fma(.25, y)
    if dtype != 'f32':
        options = {'rounding': 'nearest_even', 'saturate': True} if dtype == 'i8' else {}
        left, right = left.cast(dtype, **options), right.cast(dtype, **options)
    dot = left @ right
    value = fma(dot, input_tensor('scale', (m, 1)), input_tensor('bias', (n,))) if epilogue else dot
    return Kernel('fma_packing_'+dtype, value)


def schedule(dtype='f32', **options):
    return Schedule(matrix_engine='sme', tile=(16, 64, 32), output_layout='strided',
                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict', **options)


def composition(value, compiler, target, backend, dtype='f32', previous=False, **options):
    with ExitStack() as stack:
        if previous:
            for name in ('computed_operand', 'computed_half_operand', 'computed_int8_operand'):
                stack.enter_context(patch('aks.sme_operand_fusion.'+name, return_value=False))
        return plan_composition(value, compiler=compiler, target=target, backend=backend,
            workers=2, matrix_schedule=schedule(dtype, **options),
            vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))


class FmaFusionTests(unittest.TestCase):
    def test_lowering_and_private_materialization(self):
        import llvmlite.binding as llvm
        compiler = offline_compiler()
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            value = graph(dtype)
            for backend in ('c', 'llvm'):
                for options in ({}, {'threads': 2, 'task_rows': 16, 'shared_packing': True}):
                    before = composition(value, compiler, TARGET, backend, dtype, previous=True, **options)
                    after = composition(value, compiler, TARGET, backend, dtype, **options)
                    self.assertGreater(len(before.stages), 1)
                    self.assertEqual(len(after.stages), 1)
                    self.assertLess(after.workspace_bytes, before.workspace_bytes)
            program = lower_sme(value, schedule(dtype), TARGET)
            validate_preparations(program)
            self.assertIn('svmla_f32_m', ArmCEmitter().emit(program))
            llvm.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    def test_column_fma_and_exposed_producer_boundaries(self):
        from aks.sme_column_output import column_epilogue_views
        value = graph(epilogue=True)
        dot = next(node for node in value.nodes if node.op == 'matmul')
        self.assertIsNotNone(column_epilogue_views(value.outputs[0], dot))
        ordinary = lower_sme(value, Schedule(matrix_engine='sme'), TARGET)
        column = lower_sme(value, schedule(), TARGET)
        self.assertEqual(ordinary.workspace_bytes, column.workspace_bytes)
        self.assertIn('svread_ver_za32_f32_m', ArmCEmitter().emit(column))
        for output in ((dot, dot.args[0]), (dot, dot.args[0].sum(1))):
            result = composition(Kernel('exposed_producer', output), offline_compiler(), TARGET, 'llvm')
            self.assertGreater(len(result.stages), 1)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated LX2 SME')
class NativeFmaFusionTests(unittest.TestCase):
    def test_packing_replay_guards_and_exports(self):
        from aks import ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'fma-fusion'
            root.mkdir(parents=True, exist_ok=True)
            compiler, records = Compiler(cache_dir=root/'cache'), []
            rng = np.random.default_rng(1237)
            with NativePool(2, compiler=compiler, placement='single-numa') as pool:
                for backend in ('llvm', 'c'):
                    for dtype in ('f32', 'f16', 'bf16', 'i8'):
                        for variant in ('serial', 'shared', 'empty-k', 'singleton'):
                            shape = {'serial': (17,35,19), 'shared': (33,35,19),
                                     'empty-k': (17,35,0), 'singleton': (1,1,1)}[variant]
                            value = graph(dtype, shape)
                            options = {'threads': 2, 'task_rows': 16, 'shared_packing': True} if variant == 'shared' else {}
                            selected = composition(value, compiler, pool.target, backend, dtype, **options)
                            self.assertEqual(len(selected.stages), 1)
                            executable = selected.build(compiler, pool=pool)
                            values = {node.attr('name'): rng.integers(-8, 9, node.shape).astype('f4')[..., ::-1]
                                      for node in value.inputs}
                            outputs = [guarded_empty(node.shape, node.dtype.numpy_name) for node in value.outputs]
                            workspace = guarded_empty((executable.workspace_bytes,), 'u1')
                            output_arrays = tuple(item.array[..., ::-1] for item in outputs)
                            call = executable.prepare(**values, outputs=output_arrays, workspace=workspace.array,
                                                      buffer_checks='native', dispatch='native')
                            def check():
                                for actual, expected in zip(output_arrays, value.interpret(**values)):
                                    np.testing.assert_array_equal(actual, expected)
                                for item in outputs + [workspace]: item.check()
                            for _ in range(2):
                                values['a'][...] *= -1
                                workspace.array.fill(0xA5)
                                call()
                                check()
                            label = backend+'-'+dtype+'-'+variant
                            if variant in ('serial', 'shared'):
                                bindings = dict(values, out0=output_arrays[0])
                                directory = export_program(call.graph, root/label, bindings=bindings)
                                with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                                    with ProgramBundle(directory).prepare(bindings, pool=pool) as loaded:
                                        values['x'][...] += 1
                                        loaded()
                                        check()
                            records.append({'case': label, 'workspace_bytes': executable.workspace_bytes})
                            (root/'cases.json').write_text(json.dumps(records, indent=2)+'\n')

    def test_source_default_and_column_single_rounding(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'fma-fusion-column'
            root.mkdir(parents=True, exist_ok=True)
            compiler, records = Compiler(cache_dir=root/'cache'), []
            for backend in ('llvm', 'c'):
                value = graph()
                values = {node.attr('name'): np.full(node.shape, .25, 'f4') for node in value.inputs}
                with jit(fused_source, compiler=compiler, backend=backend) as function:
                    actual = function(*(values[name] for name in ('a', 'b', 'x', 'y')))
                    np.testing.assert_array_equal(actual, value.interpret(**values)[0])
                m, n = 17, 35
                a, b = input_tensor('a', (m, 1)), input_tensor('b', (1, n))
                row, bias = input_tensor('row', (m, 1)), input_tensor('bias', (n,))
                value = Kernel('fma_column', fma(a@b, row, bias))
                executable = compiler.build(value, backend=backend, schedule=schedule())
                inputs = {'a': np.full((m,1), 1+2**-13, 'f4'), 'b': np.ones((1,n), 'f4'),
                          'row': np.full((m,1), 1-2**-13, 'f4'), 'bias': np.full((n,), -1, 'f4')}
                for mode in ('plain', 'transpose', 'reverse', 'padded'):
                    storage, output, touched = destination((m,n), 'f4', mode)
                    call = executable.native(compiler).prepare(**inputs, outputs=(output,))
                    for _ in range(2):
                        call()
                        np.testing.assert_array_equal(output, np.full((m,n), -2**-26, 'f4'))
                        np.testing.assert_array_equal(storage[~touched], 93)
                    records.append(backend+'-'+mode)
            (root/'cases.json').write_text(json.dumps(records, indent=2)+'\n')
