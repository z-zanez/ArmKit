"""Equivalent input-view coordinates share work without changing arithmetic."""
from dataclasses import replace
from contextlib import nullcontext
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.transforms import common_subexpressions
from test_transforms import rebuilding_cse, rebuilding_cse_scope


def fixture(kind, shape):
    m, k, n = shape
    x = input_tensor('x', (m, k))
    alias = x.T.T if kind != 'reduction' else x[::-1, ::-1][::-1, ::-1]
    if kind == 'pointwise':
        value = (x + .25).tanh() + (alias + .25).tanh()
    elif kind == 'reduction':
        value = (x + .25).sum(1) + (alias + .25).sum(1)
    elif kind == 'matrix':
        b = input_tensor('b', (k, n))
        value = x @ b + alias @ b[:, :]
    else:
        raise ValueError(kind)
    return Kernel('affine_' + kind, value)


def build_composition(kernel, compiler, pool, backend, previous=False):
    from aks import plan_composition
    with rebuilding_cse_scope() if previous else nullcontext():
        plan = plan_composition(kernel, compiler=compiler, target=pool.target, backend=backend, workers=2,
            matrix_schedule=Schedule(matrix_engine='sme', tile=(16, 64, 32), output_layout='strided'),
            vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))
        return plan, plan.build(compiler, pool=pool)


class AffineCSETests(unittest.TestCase):
    def test_inverse_views_share_with_input_and_remove_duplicate_expressions(self):
        x = input_tensor('x', (13, 19))
        aliases = (x, x.T.T, x[::-1, ::-1][::-1, ::-1], x[:, :], x[None, ...][0])
        graph = Kernel('equivalent', tuple((v + .25).tanh() for v in aliases))
        result = common_subexpressions(graph)
        self.assertEqual(len(result.nodes), 4)
        self.assertTrue(all(n is result.outputs[0] for n in result.outputs))
        self.assertIs(common_subexpressions(result), result)
        self.assertEqual(len(rebuilding_cse(graph).outputs), len(result.outputs))

    def test_equivalent_shifted_slices_and_distinct_offsets(self):
        x = input_tensor('x', (7, 9))
        a, b, c = x[1:6, 1:8:2], x[::-1, ::-1][1:6, 1:8:2][::-1, ::-1], x[1:6, 2:9:2]
        graph = Kernel('slices', (a, b, c))
        result = common_subexpressions(graph)
        self.assertIs(result.outputs[0], result.outputs[1])
        self.assertIsNot(result.outputs[0], result.outputs[2])
        for order in ('C', 'F'):
            array = np.arange(63, dtype='f4').reshape(7, 9).copy(order=order)[::-1, ::-1]
            for expected, actual in zip(graph.interpret(x=array), result.interpret(x=array)):
                np.testing.assert_array_equal(actual, expected)

    def test_bits_shapes_and_dtypes_are_not_reinterpreted(self):
        for dtype, npdtype in (('f32', 'f4'), ('f16', 'f2'), ('i8', 'i1'), ('bool', '?')):
            x = input_tensor('x', (2, 4), dtype)
            graph = Kernel('typed', (x, x.T.T, x[::-1][::-1], x[1:2], x[0:1]))
            result = common_subexpressions(graph)
            self.assertIs(result.outputs[0], result.outputs[1])
            self.assertIsNot(result.outputs[3], result.outputs[4])
            array = np.array([0, -0., 1, -2, 3, -4, 5, 6], dtype=npdtype).reshape(2, 4)
            if dtype.startswith('f'):
                array[1, 0:2] = [np.nan, np.inf]
            for expected, actual in zip(graph.interpret(x=array), result.interpret(x=array)):
                np.testing.assert_array_equal(actual.view('u1'), expected.view('u1'))
        x = input_tensor('x', (2, 4))
        result = common_subexpressions(Kernel('rounding', (x, x.cast('f16').cast('f32'))))
        self.assertEqual(result.outputs[1].op, 'cast')

    def test_empty_singleton_and_scalar_views(self):
        for shape in ((0, 5), (1, 7), (7, 1), ()):
            x = input_tensor('x', shape)
            graph = Kernel('degenerate', (x, x.T.T, x[None][0]))
            result = common_subexpressions(graph)
            self.assertTrue(all(n is result.outputs[0] for n in result.outputs))
            for actual in result.interpret(x=np.zeros(shape, 'f4')):
                self.assertEqual(actual.shape, shape)

    def test_sources_input_contracts_and_immutable_graph(self):
        from aks.diagnostics import SourceInfo, SourceSpan
        x = input_tensor('x', (3, 5))
        mark = lambda n: SourceInfo((SourceSpan('views.py', n, 1, 'f', 'x[:]'),))
        a, b = replace(x[:], source=mark(10)), replace(x.T.T, source=mark(20))
        graph = Kernel('locations', (a, b))
        before = graph.to_json()
        result = common_subexpressions(graph)
        self.assertEqual(tuple(s.line for s in result.outputs[0].source.locations), (10, 20))
        self.assertEqual(graph.to_json(), before)
        self.assertIs(common_subexpressions(result), result)
        y = input_tensor('y', (3, 5))
        result = common_subexpressions(Kernel('different_inputs', (x[:], y[:])))
        self.assertEqual([n.attr('name') for n in result.inputs], ['x', 'y'])

    def test_unproved_views_effects_and_shape_checks_are_preserved(self):
        x = input_tensor('x', ('M', 'N'))
        graph = Kernel('symbolic', (x[::2], x[1::2]))
        self.assertIs(common_subexpressions(graph), graph)
        from test_source_memory import effectful_regions
        for kind in ('conditional', 'loop', 'while'):
            graph = effectful_regions(kind)
            self.assertEqual(common_subexpressions(graph).to_json(), rebuilding_cse(graph).to_json())
        a = input_tensor('a', (3, 5))
        graph = Kernel('computed', ((a + 1).T.T, a + 1))
        result = common_subexpressions(graph)
        self.assertIs(result.outputs[0], result.outputs[1])

    def test_both_arm_emitters_and_shared_packing_reuse(self):
        import llvmlite.binding as llvm
        from aks.arm import lower_sve, lower_sme
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter, ArmCEmitter, ArmLLVMEmitter
        from test_auto_schedule import TARGET
        x = input_tensor('x', (17, 37))
        value = (x + 1) * (x.T.T + 1)
        graph = Kernel('share_views', value)
        program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, 32, 1)), TARGET)
        self.assertEqual(sum(n.op == 'add' for n in program.kernel.nodes), 1)
        VectorCEmitter().emit(program)
        llvm.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
        b = input_tensor('b', (37, 29))
        program = lower_sme(Kernel('matrix_views', x.T.T @ b[:, :]),
                            Schedule(matrix_engine='sme', tile=(16, 64, 32)), TARGET)
        self.assertNotIn('transpose', [n.op for n in program.kernel.nodes])
        ArmCEmitter().emit(program)
        llvm.parse_assembly(ArmLLVMEmitter().emit(program)).verify()


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled Arm execution required')
class NativeAffineCSETests(unittest.TestCase):
    def test_compositions_live_layouts_guards_and_exports(self):
        from aks import ProgramBundle, export_program
        from aks.group_tuning import _binaries
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'affine-cse'
        root.mkdir(parents=True)
        backend = os.environ['AKS_AFFINE_BACKEND']
        old_compiler, compiler = Compiler(cache_dir=root / 'old'), Compiler(cache_dir=root / 'new')
        records = []
        rng = np.random.default_rng(997)
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for kind in ('pointwise', 'reduction', 'matrix'):
                for shape in ((5, 37, 19), (17, 129, 33)):
                    kernel = fixture(kind, shape)
                    pairs = [build_composition(kernel, c, pool, backend, previous=old)
                             for old, c in ((True, old_compiler), (False, compiler))]
                    plans, executables = zip(*pairs)
                    binaries = [_binaries(e.executable) for e in executables]
                    for layout in ('C', 'F', 'negative'):
                        arrays = {n.attr('name'):np.array(rng.uniform(-.2, .2, n.shape), dtype='f4',
                                  order='F' if layout == 'F' else 'C') for n in kernel.inputs}
                        if layout == 'negative':
                            arrays = {name:a[::-1, ::-1] for name, a in arrays.items()}
                        outputs = [guarded_empty(kernel.outputs[0].shape, 'f4') for _ in executables]
                        workspaces = [guarded_empty((e.workspace_bytes,), 'u1') for e in executables]
                        calls = [e.prepare(**arrays, outputs=(g.array[..., ::-1],), workspace=w.array,
                                 buffer_checks='native', dispatch='native')
                                 for e, g, w in zip(executables, outputs, workspaces)]
                        for _ in range(2):
                            arrays['x'] *= -.5
                            for w in workspaces:
                                w.array.fill(0xA5)
                            actual = [c()[0].copy() for c in calls]
                            np.testing.assert_array_equal(actual[0], actual[1])
                            np.testing.assert_allclose(actual[1], kernel.interpret(**arrays)[0], rtol=5e-4, atol=5e-5)
                            for guard in (*outputs, *workspaces):
                                guard.check()
                        if shape[0] == 5 and layout == 'F':
                            bindings = dict(arrays, out=outputs[1].array[..., ::-1])
                            directory = export_program(calls[1].graph, root / ('export-' + kind), bindings=bindings)
                            with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                                with ProgramBundle(directory).prepare(bindings, pool=pool) as restored:
                                    arrays['x'] *= -.5
                                    restored()
                                    np.testing.assert_array_equal(bindings['out'], calls[0]()[0])
                        records.append(dict(kind=kind, shape=shape, layout=layout, backend=backend,
                            stages=[len(p.stages) for p in plans], binaries=binaries,
                            workspace_bytes=[e.workspace_bytes for e in executables]))
                        (root / 'partial.json').write_text(json.dumps(records, indent=2) + '\n')
        (root / 'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2) + '\n')
