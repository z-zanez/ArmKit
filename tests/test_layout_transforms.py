"""Layout propagation preserves values, broadcasts, sharing and boundaries."""
from dataclasses import replace
from itertools import permutations
from contextlib import nullcontext
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.layout_transforms import propagate_transposes
from aks.transforms import common_subexpressions


def prior_scope():
    from aks.transforms import _common_subexpressions
    from test_transforms import rebuilding_cse_scope
    return rebuilding_cse_scope(_common_subexpressions)


def fixture(kind, shape):
    m, k, n = shape
    x, bias = input_tensor('x', (k, m)), input_tensor('bias', (m,))
    value = (x + bias).tanh()
    if kind == 'pointwise':
        output = value.T * .25
    elif kind == 'reduction':
        output = (value.T * .25).sum(1)
    else:
        dtype = {'matrix':'f32', 'half':'f16', 'bfloat':'bf16', 'integer':'i8'}[kind]
        if dtype == 'i8':
            value = (value * 16).cast(dtype, rounding='nearest_even', saturate=True)
        else:
            value = value.cast(dtype)
        output = value.T @ input_tensor('b', (k, n), dtype)
    return Kernel('transpose_' + kind, output)


def build_composition(kernel, compiler, pool, backend, previous=False):
    from aks import plan_composition
    with prior_scope() if previous else nullcontext():
        plan = plan_composition(kernel, compiler=compiler, target=pool.target, backend=backend, workers=2,
            matrix_schedule=matrix_schedule(kernel),
            vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))
        return plan, plan.build(compiler, pool=pool)


def matrix_schedule(kernel):
    return Schedule(matrix_engine='sme', tile=(16, 64, 32), output_layout='strided',
                    bf16_mode='sme-standard' if any(n.dtype.value == 'bf16' for n in kernel.nodes) else 'strict')


def arrays_for(kernel, rng, layout):
    arrays = {}
    for node in kernel.inputs:
        data = rng.uniform(-.4, .4, node.shape)
        if not node.dtype.floating:
            data = np.rint(data * 8)
        value = data.astype(node.dtype.numpy_name)
        value = np.array(value, order='F' if layout == 'F' else 'C')
        if layout == 'negative':
            value = value[tuple(slice(None, None, -1) for _ in value.shape)]
        arrays[node.attr('name')] = value
    return arrays


class LayoutTransformTests(unittest.TestCase):
    def check(self, kernel, arrays):
        before = kernel.to_json()
        result = common_subexpressions(kernel)
        for expected, actual in zip(kernel.interpret(**arrays), result.interpret(**arrays)):
            np.testing.assert_array_equal(np.ascontiguousarray(actual).view('u1'),
                                          np.ascontiguousarray(expected).view('u1'))
        self.assertEqual(kernel.to_json(), before)
        self.assertIs(common_subexpressions(result), result)
        Kernel.from_json(result.to_json())
        return result

    def test_computed_inverse_and_pointwise_permutations(self):
        x = input_tensor('x', (2, 3, 5))
        array = np.arange(30, dtype='f4').reshape(2, 3, 5) * .03
        for axes in permutations(range(3)):
            graph = Kernel('permuted', ((x + .125).tanh().transpose(*axes) * 2).transpose(*np.argsort(axes).tolist()))
            result = self.check(graph, {'x': array})
            self.assertNotIn('transpose', [n.op for n in result.nodes])

    def test_rank_broadcast_projection(self):
        x = input_tensor('x', (2, 3, 5))
        for shape in ((), (5,), (1, 5), (3, 1), (1, 3, 1), (2, 1, 5)):
            b = input_tensor('b', shape)
            for axes in permutations(range(3)):
                graph = Kernel('broadcast', ((x + b).tanh().transpose(*axes)))
                result = self.check(graph, {'x':np.arange(30, dtype='f4').reshape(2, 3, 5),
                                           'b':np.ones(shape, 'f4')})
                self.assertEqual(result.outputs[0].op, 'tanh')

    def test_broadcast_to_and_cast_rounding(self):
        x = input_tensor('x', (5,))
        for dtype in ('f16', 'bf16'):
            value = x.cast(dtype).cast('f32').broadcast_to(3, 5)
            graph = Kernel('rounding', (value + .123).T)
            result = self.check(graph, {'x':np.array([0., -0., 1.0004, .3333333, -1.003], 'f4')})
            self.assertEqual(sum(n.op == 'cast' for n in result.nodes), 2)
            self.assertEqual(result.outputs[0].op, 'add')
        value = (x * 3).cast('i8', rounding='nearest_even', saturate=True)
        graph = Kernel('quantized', (value.broadcast_to(3, 5) + 1).T)
        self.check(graph, {'x': np.array([-99, -.5, .5, 1.5, 99], 'f4')})

    def test_shared_arithmetic_is_not_cloned(self):
        x = input_tensor('x', (5, 5))
        value = (x + .2).tanh()
        for outputs in ((value, value.T), (value.T, value * 2), ((value + value.T).T,)):
            graph = Kernel('shared', outputs)
            self.assertIs(propagate_transposes(graph), graph)
        graph = Kernel('internal_sharing', (value * value).T)
        result = self.check(graph, {'x':np.ones((5, 5), 'f4')})
        self.assertEqual(sum(n.op == 'tanh' for n in result.nodes), 1)

    def test_reductions_effects_and_indexing_are_boundaries(self):
        x = input_tensor('x', (3, 5))
        for value in (x.sum(1, keepdims=True), (x + 1)[::2], (x + 1).reshape(5, 3)):
            graph = Kernel('boundary', value.T)
            self.assertIs(propagate_transposes(graph), graph)
        from test_source_memory import effectful_regions
        for kind in ('conditional', 'loop', 'while'):
            graph = effectful_regions(kind)
            self.assertIs(propagate_transposes(graph), graph)
        graph = Kernel('ordered', x.sum(1, keepdims=True).T.T)
        result = self.check(graph, {'x': np.arange(15, dtype='f4').reshape(3, 5)})
        self.assertEqual(result.outputs[0].op, 'sum')
        self.assertEqual(result.outputs[0].attrs, graph.outputs[0].args[0].args[0].attrs)

    def test_sources_symbolic_and_nonfinite_values(self):
        from aks.diagnostics import SourceInfo, SourceSpan
        x = input_tensor('x', ('M', 'N'))
        b = input_tensor('b', ('N',))
        mark = SourceInfo((SourceSpan('layout.py', 7, 1, 'f', 'y.T'),))
        graph = Kernel('symbolic', replace((x + b).T, source=mark))
        result = common_subexpressions(graph)
        self.assertEqual(result.outputs[0].source, mark)
        for m, n in ((2, 4), (0, 5), (1, 3)):
            arrays = {'x':np.zeros((m, n), 'f4'), 'b':np.zeros(n, 'f4')}
            if m and n == 4:
                arrays['x'][0] = [0., -0., np.nan, np.inf]
            self.check(graph.specialize({'M':m, 'N':n}), arrays)

    def test_both_emitters_and_composition_consumers(self):
        from aks import plan_composition
        from test_auto_schedule import TARGET, offline_compiler
        import llvmlite.binding as llvm
        for kind in ('pointwise', 'reduction', 'matrix', 'half', 'bfloat', 'integer'):
            for backend in ('c', 'llvm'):
                graph, compiler = fixture(kind, (5, 37, 19)), offline_compiler()
                plan = plan_composition(graph, compiler=compiler, target=TARGET, backend=backend, workers=2,
                    matrix_schedule=matrix_schedule(graph),
                    vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))
                self.assertEqual(len(plan.stages), 1)
                for stage in plan.stages:
                    source, _, _ = compiler._source(stage.kernel, backend, stage.schedule, TARGET)
                    if backend == 'llvm':
                        llvm.parse_assembly(source).verify()

    def test_diamond_grafts_retain_sharing(self):
        x = input_tensor('x', (3, 5))
        value = x.tanh().transpose(0, 1)
        for _ in range(16):
            value = value * value + .125
        graph = Kernel('diamond', value.transpose(0, 1))
        result = self.check(graph, {'x':np.full((3, 5), .125, 'f4')})
        self.assertNotIn('transpose', [n.op for n in result.nodes])
        self.assertEqual(sum(n.op == 'mul' for n in result.nodes), 16)

    def test_random_compositions_not_named_fusion_patterns(self):
        from aks import select
        rng = np.random.default_rng(8071)
        changed = 0
        for case in range(120):
            shape = tuple(int(x) for x in rng.integers(1, 5, size=3))
            x = input_tensor('x', shape)
            value, arrays = x, {'x':rng.uniform(-.4, .4, shape).astype('f4')}
            for step in range(6):
                operation = int(rng.integers(5))
                if operation == 0:
                    value = value.transpose(*[int(a) for a in rng.permutation(3)])
                elif operation == 1:
                    rank = int(rng.integers(1, 4))
                    dims = tuple(d if rng.integers(2) else 1 for d in value.shape[-rank:])
                    bias = input_tensor('bias_' + str(step), dims)
                    arrays[bias.attr('name')] = rng.uniform(-.1, .1, dims).astype('f4')
                    value = value + bias
                elif operation == 2:
                    value = value.cast('f16').cast('f32')
                elif operation == 3:
                    value = select(value > 0, value * .5, value + .125)
                else:
                    value = value.tanh()
            graph = Kernel('random_' + str(case), value.T)
            result = self.check(graph, arrays)
            changed += graph.digest != result.digest
        self.assertGreater(changed, 60)

    def test_explicit_dependencies_do_not_move(self):
        from aks.assertions import after
        from aks.ir import as_tensor
        from aks.source_memory import buffer_input, memory_operation, memory_token
        x = input_tensor('x', (3, 5))
        ref = buffer_input('buffer', (1,), 'i32')
        effect = memory_operation(as_tensor(0, 'i32'), ref, 0, 1, operation='add', order='acq_rel')
        graph = Kernel('ordered_effect', after(memory_token(effect), x + 1).T)
        self.assertIs(propagate_transposes(graph), graph)
        from aks.transforms import _common_subexpressions
        self.assertEqual(common_subexpressions(graph).to_json(), _common_subexpressions(graph).to_json())


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled Arm execution required')
class NativeLayoutTransformTests(unittest.TestCase):
    def test_compositions_live_layouts_guards_and_exports(self):
        from aks import ProgramBundle, export_program
        from aks.group_tuning import _binaries
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'layout-transforms'
        root.mkdir(parents=True)
        backend = os.environ['AKS_LAYOUT_BACKEND']
        old_compiler, compiler = Compiler(cache_dir=root / 'old'), Compiler(cache_dir=root / 'new')
        records = []
        rng = np.random.default_rng(2837)
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for kind in ('pointwise', 'reduction', 'matrix', 'half', 'bfloat', 'integer'):
                for shape in ((5, 37, 19), (17, 129, 33)):
                    kernel = fixture(kind, shape)
                    pairs = [build_composition(kernel, c, pool, backend, previous=old)
                             for old, c in ((True, old_compiler), (False, compiler))]
                    plans, executables = zip(*pairs)
                    binaries = [_binaries(e.executable) for e in executables]
                    for layout in ('C', 'F', 'negative'):
                        arrays = arrays_for(kernel, rng, layout)
                        dtype = 'i4' if kind == 'integer' else 'f4'
                        outputs = [guarded_empty(kernel.outputs[0].shape, dtype) for _ in executables]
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
                            np.testing.assert_allclose(actual[1], kernel.interpret(**arrays)[0],
                                                       rtol=4e-3 if kind == 'bfloat' else 5e-4, atol=4e-4)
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


if __name__ == '__main__':
    unittest.main()
