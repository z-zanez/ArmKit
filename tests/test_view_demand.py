from contextlib import contextmanager
from dataclasses import replace
from itertools import permutations
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, select
from aks.transforms import common_subexpressions
from aks.view_demand import propagate_slices


@contextmanager
def prior_scope():
    with patch('aks.view_demand.propagate_slices', side_effect=lambda graph: graph):
        yield


def fixture(kind, shape):
    m, k, n = shape
    x = input_tensor('x', (2*m+1, 2*k+1))
    bias = input_tensor('bias', (2*k+1,))
    value = (x + bias) * (x + .25)
    if kind == 'pointwise':
        result = value[1::2, -2::-2] + .125
    elif kind == 'reduction':
        result = value[1::2, -2::-2].sum(1)
    else:
        dtype = {'matrix': 'f32', 'half': 'f16', 'bfloat': 'bf16', 'integer': 'i8'}[kind]
        value = ((value * 8).cast(dtype, rounding='nearest_even', saturate=True)
                 if dtype == 'i8' else value.cast(dtype))
        result = value[1::2, -2::-2] @ input_tensor('b', (k, n), dtype)
    return Kernel('slice_' + kind, result)


def build_composition(graph, compiler, pool, backend, previous=False):
    from contextlib import nullcontext
    from aks import plan_composition
    from test_layout_transforms import matrix_schedule
    with prior_scope() if previous else nullcontext():
        plan = plan_composition(graph, compiler=compiler, target=pool.target, backend=backend, workers=2,
            matrix_schedule=matrix_schedule(graph),
            vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))
        return plan, plan.build(compiler, pool=pool)


class ViewDemandTests(unittest.TestCase):
    def check(self, graph, arrays):
        before = graph.to_json()
        result = common_subexpressions(graph)
        for expected, actual in zip(graph.interpret(**arrays), result.interpret(**arrays)):
            self.assertEqual(actual.shape, expected.shape)
            np.testing.assert_array_equal(np.ascontiguousarray(actual).view('u1'),
                                          np.ascontiguousarray(expected).view('u1'))
        self.assertEqual(graph.to_json(), before)
        self.assertIs(common_subexpressions(result), result)
        Kernel.from_json(result.to_json())
        return result

    def test_slices_integers_newaxes_and_empty_views(self):
        x = input_tensor('x', (3, 5, 7))
        array = np.linspace(-1, 1, 105, dtype='f4').reshape(3, 5, 7)
        for key in ((slice(None, None, -1), slice(1, 5, 2), slice(5, None, -2)),
                    (None, 1, Ellipsis, -1, None), (2, 3, 4),
                    (slice(0, 0), Ellipsis), (Ellipsis, slice(-1, None, -1)),
                    (None, Ellipsis, None), (Ellipsis,)):
            with self.subTest(key=key):
                graph = Kernel('slice', ((x + .5) * (x - .25))[key])
                result = self.check(graph, {'x': array})
                if key != (Ellipsis,):
                    self.assertEqual(result.outputs[0].op, 'mul')
        from aks.ir import as_tensor
        graph = Kernel('constant_axes', as_tensor(3., 'f32')[None, None])
        self.check(graph, {})

    def test_broadcast_operands_and_transposed_demands(self):
        x = input_tensor('x', (2, 3, 5))
        for dims in ((), (5,), (1, 5), (3, 1), (1, 3, 1), (2, 1, 5)):
            bias = input_tensor('bias', dims)
            for order in permutations(range(3)):
                value = (x + bias).transpose(*order)
                graph = Kernel('broadcast', value[::-1, 1:, ::-2])
                self.check(graph, {'x':np.arange(30, dtype='f4').reshape(2, 3, 5),
                                   'bias':np.ones(dims, 'f4')})

    def test_nested_indices_casts_and_singletons(self):
        x = input_tensor('x', (1, 9))
        array = np.array([[0., -0., 1.0004, .3333333, -1.003, 99, -99, np.inf, np.nan]], 'f4')
        for dtype in ('f16', 'bf16'):
            value = x.cast(dtype).cast('f32').broadcast_to(4, 9)
            graph = Kernel('nested', ((value[::-2, 1::2] + .125).T[::-1])[None, ...])
            result = self.check(graph, {'x':array})
            self.assertEqual(sum(n.op == 'cast' for n in result.nodes), 2)
        for key in ((slice(0, 0), slice(None)), (0, slice(None, None, -2))):
            self.check(Kernel('singleton', (x + .125)[key]), {'x':array})
        value = (x * 3).cast('i8', rounding='nearest_even', saturate=True)
        self.check(Kernel('integer', value[:, ::-2]), {'x':np.nan_to_num(array)})

    def test_shared_public_conflicting_and_retained_work(self):
        x = input_tensor('x', (5, 7))
        value = (x + .25) * (x - .125)
        for outputs in ((value, value[::2]), (value[::2], value[::-2]),
                        ((value + value[::-1])[::2],)):
            graph = Kernel('shared', outputs)
            self.assertIs(propagate_slices(graph), graph)
        viewed = value.T
        for outputs in ((viewed, viewed[::2]), (viewed * 2, viewed[::2])):
            graph = Kernel('public_view', outputs)
            self.assertIs(propagate_slices(graph), graph)
        graph = Kernel('private_diamond', (value * value)[::2])
        result = self.check(graph, {'x':np.ones(x.shape, 'f4')})
        self.assertEqual(sum(n.op == 'mul' for n in result.nodes), 2)

    def test_boundaries_symbolic_shapes_and_provenance(self):
        from aks.diagnostics import SourceInfo, SourceSpan
        from aks.assertions import after
        x = input_tensor('x', (3, 7))
        for value in (x.sum(1), (x + 1).reshape(7, 3), after(input_tensor('token', (), 'i32'), x + 1)):
            graph = Kernel('boundary', value[::2])
            self.assertIs(propagate_slices(graph), graph)
        mark = SourceInfo((SourceSpan('slice.py', 7, 1, 'f', 'x[::2]'),))
        graph = Kernel('provenance', replace((x + 1)[::2], source=mark))
        result = self.check(graph, {'x':np.ones(x.shape, 'f4')})
        self.assertEqual(result.outputs[0].source, mark)
        symbolic = input_tensor('x', ('M', 'N'))
        graph = Kernel('symbolic', (symbolic + .25)[::2, ::-1])
        self.assertIs(propagate_slices(graph), graph)
        self.check(graph.specialize({'M':3, 'N':7}), {'x':np.ones((3, 7), 'f4')})

    def test_random_affine_expression_regions(self):
        rng = np.random.default_rng(9432)
        for case in range(160):
            x = input_tensor('x', (3, 5, 7))
            arrays, value = {'x':rng.uniform(-.5, .5, x.shape).astype('f4')}, x
            for _ in range(5):
                operation = int(rng.integers(4))
                if operation == 0:
                    value = value.transpose(*[int(a) for a in rng.permutation(len(value.shape))])
                elif operation == 1:
                    value = value[tuple(slice(None, None, int(rng.choice([-2, -1, 1, 2]))) for _ in value.shape)]
                elif operation == 2:
                    value = value.cast('f16').cast('f32')
                else:
                    value = select(value > 0, value * .5, value + .125)
            graph = Kernel('random_' + str(case), (value + .25)[::2])
            self.check(graph, arrays)

    def test_random_rank_changes_and_broadcast_demands(self):
        rng = np.random.default_rng(84403)
        for case in range(180):
            x = input_tensor('x', (3, 5, 7))
            arrays, value = {'x':rng.uniform(-.5, .5, x.shape).astype('f4')}, x
            for step in range(4):
                dims = tuple(dim if rng.integers(2) else 1 for dim in value.shape)
                bias = input_tensor('b'+str(step), dims)
                arrays[bias.attr('name')] = rng.uniform(-.1, .1, dims).astype('f4')
                value = (value + bias) * .5
                key = []
                for dim in value.shape:
                    if rng.integers(3) == 0: key.append(None)
                    if dim and rng.integers(4) == 0:
                        key.append(int(rng.integers(-dim, dim)))
                    else:
                        key.append(slice(int(rng.integers(-8, 9)), int(rng.integers(-8, 9)), int(rng.choice([-3, -1, 1, 2]))))
                if rng.integers(2): key.append(None)
                value = value[tuple(key)]
            self.check(Kernel('rank_changes_'+str(case), value), arrays)

    def test_emitters_and_composition_partition(self):
        from aks import plan_composition
        from test_auto_schedule import TARGET, offline_compiler
        from test_layout_transforms import matrix_schedule
        from llvmlite import binding
        for kind in ('pointwise', 'reduction', 'matrix', 'half', 'bfloat', 'integer'):
            for backend in ('c', 'llvm'):
                graph, compiler = fixture(kind, (5, 37, 19)), offline_compiler()
                plan = plan_composition(graph, compiler=compiler, target=TARGET, backend=backend, workers=2,
                    matrix_schedule=matrix_schedule(graph),
                    vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))
                self.assertEqual(len(plan.stages), 1)
                for stage in plan.stages:
                    source, _, _ = compiler._source(stage.kernel, backend, stage.schedule, TARGET)
                    if backend == 'llvm': binding.parse_assembly(source).verify()


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled Arm execution required')
class NativeViewDemandTests(unittest.TestCase):
    def test_measured_binary_identity(self):
        from aks.runtime import Compiler
        from aks.pool import NativePool
        from aks.group_tuning import _binaries
        expectations = os.environ.get('AKS_VIEW_EXPECTATIONS')
        if not expectations: self.skipTest('measured binary expectations not supplied')
        backend = os.environ['AKS_LAYOUT_BACKEND']
        compiler, records = Compiler(), []
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for row in json.loads(Path(expectations).read_text()):
                if row['backend'] != backend: continue
                plan, executable = build_composition(fixture(row['kind'], tuple(row['shape'])), compiler, pool, backend)
                binaries = _binaries(executable.executable)
                self.assertEqual([b['sha256'] for b in binaries], row['sha256'])
                self.assertEqual(executable.workspace_bytes, row['workspace_bytes'])
                self.assertEqual(len(plan.stages), row['stages'])
                records.append(dict(row, binaries=binaries))
        self.assertEqual(len(records), 12)
        output = Path(os.environ['AKS_TEST_ARTIFACTS'])/'view-demand-identities.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(dict(status='passed', records=records), indent=2)+'\n')

    def test_compositions_replay_guards_and_exports(self):
        from test_layout_transforms import NativeLayoutTransformTests
        # Reuse the same guarded full-composition protocol with new fixtures.
        with patch('test_layout_transforms.fixture', fixture), \
             patch('test_layout_transforms.build_composition', build_composition):
            NativeLayoutTransformTests.test_compositions_live_layouts_guards_and_exports(self)

    def test_rank_three_source_special_values_and_output_strides(self):
        from aks import jit, OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        from test_sve_row_fusion import exact_equal
        def indexed(x, bias):
            value = (x + bias).cast('f16').cast('f32')
            value = select(value > 0, value * .5, value + .125)
            return value[::-1, 1::2, ::-2]
        backend = os.environ['AKS_LAYOUT_BACKEND']
        compiler = Compiler()
        x, bias = input_tensor('x', (3, 7, 19)), input_tensor('bias', (19,))
        graph = Kernel('indexed_source', indexed(x, bias))
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided')
        with prior_scope(): old = compiler.build(graph, backend=backend, schedule=schedule)
        new = compiler.build(graph, backend=backend, schedule=schedule)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'bundle'
            export_bundle(new, path)
            with patch.object(Compiler, 'build', side_effect=AssertionError('deployment compiled')):
                deployed = OperatorBundle(path).load()
            rng = np.random.default_rng(712)
            bias_array = rng.uniform(-.25, .25, 19).astype('f4')
            values = rng.uniform(-1, 1, x.shape).astype('f4')
            for view in (values, np.asfortranarray(values), values[..., ::-1]):
                guard = guarded_empty(graph.outputs[0].shape, 'f4')
                scratch = guarded_empty((new.workspace_bytes,), 'u1')
                call = new.prepare(x=view, bias=bias_array, outputs=(guard.array[..., ::-1],), workspace=scratch.array)
                for special in (False, True):
                    if special:
                        view[...] = np.resize(np.array([np.inf, -np.inf, np.nan, -0., 0., 1.0004], 'f4'), view.shape)
                    with np.errstate(all='ignore'):
                        exact_equal(call()[0], old(x=view, bias=bias_array)[0])
                        exact_equal(deployed(x=view, bias=bias_array)[0], old(x=view, bias=bias_array)[0])
                    guard.check()
                    scratch.check()
            with jit(indexed, compiler=compiler, backend=backend, schedule=schedule) as function:
                values = rng.uniform(-1, 1, x.shape).astype('f4')
                call = function.compile(values, bias_array).prepare(values, bias_array)
                for _ in range(3):
                    values *= .5
                    exact_equal(call(), old(x=values, bias=bias_array)[0])
        output = Path(os.environ['AKS_TEST_ARTIFACTS'])/'view-demand-source.json'
        output.write_text(json.dumps(dict(status='passed', backend=backend))+'\n')


if __name__ == '__main__': unittest.main()
