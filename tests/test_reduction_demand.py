"""Non-reduced affine demands preserve each reduction's complete input order."""
from contextlib import nullcontext
from dataclasses import replace
from itertools import permutations
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.transforms import common_subexpressions
from aks.view_demand import propagate_slices
from reduction_demand_candidate import candidate


def fixture(kind, shape):
    m, k, n = shape
    if kind == 'column':
        x = input_tensor('x', (k, 4*m+1))
        value = (x + .25).sum(0)[1::4]
    elif kind == 'nested':
        x = input_tensor('x', (4*m+1, 7, k))
        value = ((x + .125).sum(2) * .5).sum(1)[1::4]
    else:
        x = input_tensor('x', (4*m+1, k))
        operation = 'sum' if kind in {'row', 'half', 'matrix'} else kind
        source = (x + .25).cast('f16').cast('f32') if kind == 'half' else x + .25
        value = getattr(source, operation)(1)[1::4]
    if kind == 'matrix':
        value = value[:, None] @ input_tensor('b', (1, n))
    return Kernel('reduction_demand_' + kind, value)


def build_composition(graph, compiler, pool, backend, optimized=True):
    from aks import plan_composition
    from test_layout_transforms import matrix_schedule
    with candidate() if optimized else nullcontext():
        plan = plan_composition(graph, compiler=compiler, target=pool.target, backend=backend, workers=2,
            matrix_schedule=matrix_schedule(graph),
            vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))
        return plan, plan.build(compiler, pool=pool)


def plan_record(plan):
    return dict(kernel=plan.kernel.to_dict(include_sources=False), backend=plan.backend,
        dependencies=plan.dependencies, intermediate_layout=plan.intermediate_layout,
        scratch_layout=plan.scratch_layout, workspace_bytes=plan.workspace_bytes,
        stages=[dict(kernel=s.kernel.to_dict(include_sources=False), schedule=s.schedule.to_dict(),
                     inputs=s.inputs, outputs=s.outputs) for s in plan.stages])


class ReductionDemandTests(unittest.TestCase):
    def check(self, graph, arrays):
        before = graph.to_json()
        with candidate():
            result = common_subexpressions(graph)
            with np.errstate(all='ignore'):
                for expected, actual in zip(graph.interpret(**arrays), result.interpret(**arrays)):
                    self.assertEqual(expected.shape, actual.shape)
                    np.testing.assert_array_equal(np.ascontiguousarray(actual).view('u1'),
                                                  np.ascontiguousarray(expected).view('u1'))
            self.assertEqual(graph.to_json(), before)
            self.assertIs(common_subexpressions(result), result)
            restored = Kernel.from_json(result.to_json())
            self.assertEqual(restored.to_json(), result.to_json())
        return result

    def test_axes_kept_dimensions_and_permutations(self):
        rng = np.random.default_rng(187)
        x = input_tensor('x', (3, 5, 7))
        array = rng.uniform(-1, 1, x.shape).astype('f4')
        for op in ('sum', 'min', 'max', 'argmin', 'argmax'):
            for axis in range(3):
                for keepdims in (False, True):
                    value = getattr(x + .25, op)(axis, keepdims=keepdims)
                    for order in permutations(range(len(value.shape))):
                        graph = Kernel('axis', value.transpose(*order)[::-2])
                        result = self.check(graph, {'x': array})
                        reductions = [n for n in result.nodes if n.op == op]
                        self.assertEqual(len(reductions), 1)
                        reduced = reductions[0]
                        self.assertEqual(reduced.args[0].shape[reduced.attr('axis')], x.shape[axis])

    def test_fixed_coordinates_newaxes_and_empty_demands(self):
        x = input_tensor('x', (3, 5, 7))
        array = np.arange(105, dtype='f4').reshape(x.shape) * .125
        for keepdims in (False, True):
            value = (x + .25).sum(1, keepdims=keepdims)
            keys = ((None, Ellipsis, None), (1, Ellipsis, -1),
                    (slice(0, 0), Ellipsis), (slice(None, None, -2), Ellipsis))
            if keepdims:
                keys += ((slice(None), 0, slice(None, None, -2)),
                         (slice(None), slice(0, 0), slice(None)))
            for key in keys:
                self.check(Kernel('rank', value[key]), {'x': array})
            self.check(Kernel('empty_newaxis', value[None, ...][:0]), {'x': array})

    def test_inserted_axes_do_not_inflate_reduction_rank(self):
        x = input_tensor('x', (17, 19))
        graph = Kernel('newaxis', (x + .25).sum(1)[1::4, None])
        result = self.check(graph, {'x': np.ones(x.shape, 'f4')})
        reduced = next(n for n in result.nodes if n.op == 'sum')
        self.assertEqual(reduced.args[0].shape, (4, 19))
        self.assertEqual(reduced.attr('axis'), 1)
        self.assertEqual(result.outputs[0].shape, (4, 1))

    def test_nested_reductions_casts_and_broadcasts(self):
        x = input_tensor('x', (5, 7, 9))
        b = input_tensor('b', (1, 7, 1))
        rng = np.random.default_rng(824)
        arrays = {'x': rng.uniform(-.5, .5, x.shape).astype('f4'), 'b': np.ones(b.shape, 'f4')}
        for dtype in ('f16', 'bf16', 'i8'):
            value = ((x + b) * 4)
            value = (value.cast(dtype, rounding='nearest_even', saturate=True)
                     if dtype == 'i8' else value.cast(dtype))
            value = value.cast('f32').sum(2, keepdims=True)
            value = (value + .25).max(1)[::-2, None, :]
            result = self.check(Kernel('nested', value), arrays)
            self.assertEqual(sum(n.op == 'cast' for n in result.nodes), 2)
        value = ((x + b).sum(2) + input_tensor('bias', (7,))).sum(1)[::2]
        self.check(Kernel('bias', value), {**arrays, 'bias': np.ones(7, 'f4')})

    def test_special_values_ties_order_and_provenance(self):
        from aks.diagnostics import SourceInfo, SourceSpan
        x = input_tensor('x', (7, 9))
        arrays = {'x': np.resize(np.array([np.nan, np.inf, -np.inf, 0., -0., 1., 1., -1., -1.], 'f4'), x.shape)}
        mark = SourceInfo((SourceSpan('demand.py', 17, 1, 'f', 'r[::2]'),))
        for op in ('sum', 'min', 'max', 'argmin', 'argmax'):
            graph = Kernel('special', replace(getattr(x, op)(1)[::2], source=mark))
            result = self.check(graph, arrays)
            self.assertEqual(result.outputs[0].source, mark)
        graph = Kernel('ordered', (x + .125).sum(1, order='reassociated')[::2])
        result = self.check(graph, {'x': np.ones(x.shape, 'f4')})
        self.assertEqual(result.outputs[0].attr('order'), 'reassociated')

    def test_public_shared_effectful_and_conflicting_regions_stay(self):
        from aks.assertions import after
        x = input_tensor('x', (5, 7))
        value = (x + .25).sum(1)
        for outputs in ((value, value[::2]), (value[::2], value[::-2]),
                        ((value + value[::-1])[::2],),
                        (after(input_tensor('token', (), 'i32'), x + 1).sum(1)[::2],),
                        ((x + .25).reshape(7, 5).sum(1)[::2],)):
            graph = Kernel('boundary', outputs)
            with candidate(): self.assertIs(propagate_slices(graph), graph)
        graph = Kernel('shared_input', ((x + 1), (x + 1).sum(1)[::2]))
        result = self.check(graph, {'x': np.ones(x.shape, 'f4')})
        self.assertEqual(len(result.outputs), 2)

    def test_random_reduction_expression_regions(self):
        rng = np.random.default_rng(883)
        for case in range(180):
            x = input_tensor('x', (3, 5, 7))
            array = rng.uniform(-1, 1, x.shape).astype('f4')
            value = x
            for step in range(3):
                if value.shape and rng.integers(2):
                    op = str(rng.choice(['sum', 'min', 'max']))
                    value = getattr(value, op)(int(rng.integers(len(value.shape))), keepdims=bool(rng.integers(2)))
                value = (value + .125).cast('f16').cast('f32')
                if value.shape:
                    value = value.transpose(*map(int, rng.permutation(len(value.shape))))
                    value = value[tuple(slice(None, None, int(rng.choice([-2, -1, 1, 2]))) for _ in value.shape)]
                else:
                    value = value[None]
            self.check(Kernel('random_' + str(case), value), {'x': array})

    def test_typed_axes_and_symbolic_specialization(self):
        rng = np.random.default_rng(405)
        for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
            x = input_tensor('x', (3, 5, 7), dtype)
            arrays = {'x': rng.integers(0, 8, size=x.shape).astype(x.dtype.numpy_name)}
            for axis in range(3):
                for kept in (False, True):
                    values = tuple(getattr(x, op)(axis, keepdims=kept)[::-2]
                                   for op in ('sum', 'max', 'min', 'argmax', 'argmin'))
                    self.check(Kernel('typed', values), arrays)
        x = input_tensor('x', ('M', 'K'))
        graph = Kernel('symbolic', (x + .125).sum(1)[::2])
        with candidate(): self.assertIs(propagate_slices(graph), graph)
        self.check(graph.specialize({'M': 7, 'K': 19}), {'x': np.ones((7, 19), 'f4')})

    def test_emitters_and_composition(self):
        from aks import plan_composition
        from test_auto_schedule import TARGET, offline_compiler
        from test_layout_transforms import matrix_schedule
        from llvmlite import binding
        records = []
        for kind in ('row', 'column', 'nested', 'half', 'min', 'max', 'argmin', 'argmax', 'matrix'):
            graph, compiler = fixture(kind, (9, 37, 19)), offline_compiler()
            for backend in ('c', 'llvm'):
                with candidate():
                    plan = plan_composition(graph, compiler=compiler, target=TARGET, backend=backend, workers=2,
                        matrix_schedule=matrix_schedule(graph),
                        vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))
                    for stage in plan.stages:
                        source, _, _ = compiler._source(stage.kernel, backend, stage.schedule, TARGET)
                        if backend == 'llvm': binding.parse_assembly(source).verify()
                records.append((kind, backend, len(plan.stages)))
        self.assertEqual(len(records), 18)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled Arm execution required')
class NativeReductionDemandTests(unittest.TestCase):
    def test_typed_axes_and_source_entry(self):
        from aks import jit, export_bundle, OperatorBundle
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        from test_sve_axis_reduction import exact_equal
        backend, compiler = os.environ['AKS_LAYOUT_BACKEND'], Compiler()
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided')
        rng, records = np.random.default_rng(885), []
        for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
            x = input_tensor('x', (3, 5, 19), dtype)
            for axis, kept in ((0, False), (1, True), (2, False)):
                graph = Kernel('typed_demand', tuple(getattr(x, op)(axis, keepdims=kept)[::-2]
                                                   for op in ('sum', 'max', 'min', 'argmax', 'argmin')))
                old = compiler.build(graph, backend=backend, schedule=schedule)
                with candidate(): new = compiler.build(graph, backend=backend, schedule=schedule)
                for layout in ('C', 'F', 'negative'):
                    values = rng.integers(0, 8, x.shape).astype(x.dtype.numpy_name)
                    if layout == 'F': values = np.asfortranarray(values)
                    elif layout == 'negative': values = values[::-1, ::-1, ::-1]
                    guards = [guarded_empty(n.shape, n.dtype.numpy_name) for n in graph.outputs]
                    scratch = guarded_empty((new.workspace_bytes,), 'u1')
                    call = new.prepare(x=values, outputs=tuple(g.array for g in guards), workspace=scratch.array)
                    for _ in range(2):
                        values[...] = values + 1
                        actual, expected = call(), old(x=values)
                        for a, e in zip(actual, expected): exact_equal(a, e)
                        for guard in (*guards, scratch): guard.check()
                    records.append(dict(dtype=dtype, axis=axis, keepdims=kept, layout=layout, status='passed'))
        def reduced(x):
            return (x + .25).sum(1)[1::3]
        values = rng.uniform(-1, 1, (31, 65)).astype('f4')
        x = input_tensor('x', values.shape)
        graph = Kernel('source_demand', reduced(x))
        old = compiler.build(graph, backend=backend, schedule=schedule)
        with candidate(), jit(reduced, compiler=compiler, backend=backend, schedule=schedule) as function:
            call = function.compile(values).prepare(values)
            for _ in range(3):
                values *= .5
                exact_equal(call(), old(x=values)[0])
            new = compiler.build(graph, backend=backend, schedule=schedule)
        with tempfile.TemporaryDirectory() as tmp:
            export_bundle(new, Path(tmp)/'operator')
            with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('deployment compiled')):
                deployed = OperatorBundle(Path(tmp)/'operator').load()
                exact_equal(deployed(x=values)[0], old(x=values)[0])
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])
        root.mkdir(parents=True, exist_ok=True)
        (root/'reduction-demand-typed.json').write_text(json.dumps(dict(status='passed', records=records), indent=2)+'\n')

    def test_replay_guards_and_exports(self):
        from aks import export_program, ProgramBundle
        from aks.runtime import Compiler
        from aks.pool import NativePool
        from aks.testing import guarded_empty
        from test_layout_transforms import arrays_for
        from test_sve_row_fusion import exact_equal
        backend, compiler = os.environ['AKS_LAYOUT_BACKEND'], Compiler()
        rng, records = np.random.default_rng(781), []
        with NativePool(2, compiler=compiler, placement='single-numa') as pool, tempfile.TemporaryDirectory() as tmp:
            for kind in ('row', 'column', 'nested', 'half', 'min', 'max', 'argmin', 'argmax', 'matrix'):
                graph = fixture(kind, (17, 65, 33))
                _, old = build_composition(graph, compiler, pool, backend, False)
                _, new = build_composition(graph, compiler, pool, backend)
                for layout in ('C', 'F', 'negative'):
                    arrays = arrays_for(graph, rng, layout)
                    output = guarded_empty(graph.outputs[0].shape, graph.outputs[0].dtype.numpy_name)
                    scratch = guarded_empty((new.workspace_bytes,), 'u1')
                    call = new.prepare(**arrays, outputs=(output.array[::-1],), workspace=scratch.array,
                                       buffer_checks='native', dispatch='native')
                    control = old.prepare(**arrays, buffer_checks='native', dispatch='native')
                    for replay in range(3):
                        scratch.array.fill(0xA5)
                        if replay == 1:
                            arrays['x'] *= .5
                        elif replay == 2 and kind not in {'half', 'matrix'}:
                            arrays['x'][...] = np.resize(np.array([0., -0., np.nan, np.inf, -np.inf, .25], 'f4'), arrays['x'].shape)
                        with np.errstate(all='ignore'):
                            expected, actual = control(), call()
                            exact_equal(actual[0], expected[0])
                        output.check()
                        scratch.check()
                    records.append(dict(kind=kind, layout=layout, status='passed'))
                arrays = arrays_for(graph, rng, 'negative')
                for label, executable in (('old', old), ('new', new)):
                    path = Path(tmp)/f'{kind}-{label}'
                    output = np.empty(graph.outputs[0].shape, dtype=graph.outputs[0].dtype.numpy_name)
                    live = executable.prepare(**arrays, outputs=(output,))
                    bindings = dict(arrays, out=output)
                    export_program(live.graph, path, bindings=bindings)
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('deployment compiled')):
                        with ProgramBundle(path).prepare(bindings, pool=pool) as deployed:
                            for _ in range(2):
                                arrays['x'] *= .5
                                deployed()
                                actual = output.copy()
                                exact_equal(actual, live()[0])
        output = Path(os.environ['AKS_TEST_ARTIFACTS'])/'reduction-demand-native.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(dict(status='passed', backend=backend, records=records), indent=2)+'\n')


if __name__ == '__main__': unittest.main()
