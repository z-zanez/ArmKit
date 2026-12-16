"""General linear-layout propagation, independent of operator names."""
from contextlib import contextmanager
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, select
from aks.reshape_propagation import propagate_reshapes
from aks.transforms import common_subexpressions


@contextmanager
def previous():
    with patch('aks.reshape_propagation.propagate_reshapes', lambda graph: graph):
        yield


def fixture(kind='math', shape=(17, 128)):
    x = input_tensor('x', shape)
    if kind == 'math':
        value = (x * .25 + .5).exp()
    elif kind == 'typed':
        value = (x + .125).cast('f16').cast('f32') * .5
    elif kind == 'predicate':
        value = select(x > .25, x * .5, x + 1)
    elif kind == 'arithmetic':
        value = ((x + .25) * (x - .25)).abs() + .125
    else:
        raise ValueError(kind)
    return Kernel('reshape_' + kind, value.reshape(shape[1] // 4, shape[0] * 4))


class ReshapePropagationTests(unittest.TestCase):
    def test_single_element_shapes_preserve_pointwise_types(self):
        shapes = ((), (1,), (1, 1), (1, 1, 1))
        for source_shape in shapes:
            x, y = input_tensor('x', source_shape), input_tensor('y', source_shape)
            expressions = (x*y, x+x.abs(), x*.25+1, x.cast('f16').cast('f32'),
                           select(x>0, x, y))
            for target_shape in shapes:
                for value in expressions:
                    graph = Kernel('singleton', value.reshape(target_shape))
                    result = common_subexpressions(graph)
                    self.assertEqual(result.outputs[0].shape, target_shape)
                    self.assertIs(common_subexpressions(result), result)
                    Kernel.from_json(result.to_json())
                    for scalar in (0., -0., -2., np.inf, np.nan):
                        arrays = dict(x=np.full(source_shape, scalar, 'f4'),
                                      y=np.full(source_shape, -.5, 'f4'))
                        arrays = {node.attr('name'):arrays[node.attr('name')] for node in graph.inputs}
                        with np.errstate(all='ignore'):
                            expected, actual = graph.interpret(**arrays)[0], result.interpret(**arrays)[0]
                        np.testing.assert_array_equal(actual, expected)
                        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))

    def test_pure_arithmetic_casts_predicates_and_special_values(self):
        rng = np.random.default_rng(811)
        for kind in ('math', 'typed', 'predicate', 'arithmetic'):
            for shape in ((5, 12), (17, 128)):
                graph = fixture(kind, shape)
                before = graph.to_json()
                result = common_subexpressions(graph)
                self.assertNotEqual(result.outputs[0].op, 'reshape')
                arrays = rng.uniform(-1, 1, shape).astype('f4')
                arrays.flat[:4] = [0., -0., np.nan, np.inf]
                with np.errstate(all='ignore'):
                    expected, actual = graph.interpret(x=arrays)[0], result.interpret(x=arrays)[0]
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
                self.assertEqual(graph.to_json(), before)
                self.assertIs(common_subexpressions(result), result)
                Kernel.from_json(result.to_json())

    def test_scalar_broadcast_and_private_diamond(self):
        x, scale = input_tensor('x', (3, 8)), input_tensor('s', (1, 1))
        value = (x + scale.sqrt()).tanh()
        graph = Kernel('diamond', (value * value).reshape(6, 4))
        result = common_subexpressions(graph)
        self.assertEqual(sum(n.op == 'tanh' for n in result.nodes), 1)
        arrays = dict(x=np.ones((3, 8), 'f4'), s=np.ones((1, 1), 'f4'))
        np.testing.assert_array_equal(graph.interpret(**arrays)[0], result.interpret(**arrays)[0])

    def test_shared_values_broadcasts_reductions_and_effects_are_boundaries(self):
        x = input_tensor('x', (3, 8))
        value = (x + .5).exp()
        graphs = [Kernel('shared', (value, value.reshape(6, 4))),
                  Kernel('shared_use', (value * 2, value.reshape(6, 4))),
                  Kernel('computed_broadcast', (x + input_tensor('b', (8,)).exp()).reshape(6, 4)),
                  Kernel('reduction', x.sum(1).reshape(1, 3)),
                  Kernel('empty', (input_tensor('z', (0, 8)) + 1).reshape(0, 4))]
        from aks.assertions import after
        effect = after(input_tensor('token', (), 'i32'), x)
        graphs.append(Kernel('effect', (effect + 1).reshape(6, 4)))
        for graph in graphs:
            self.assertIs(propagate_reshapes(graph), graph)

    def test_both_emitters_expose_vector_math_without_new_workspace(self):
        from test_auto_schedule import TARGET, offline_compiler
        compiler = offline_compiler()
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1))
        graph = fixture()
        for backend in ('c', 'llvm'):
            with previous():
                before = compiler._source(graph, backend, schedule, TARGET)
            after = compiler._source(graph, backend, schedule, TARGET)
            self.assertNotEqual(before, after)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeReshapePropagationTests(unittest.TestCase):
    def test_single_element_native_and_exports(self):
        from pathlib import Path
        from aks.runtime import Compiler
        from aks import export_bundle, load_bundle
        from aks.testing import guarded_empty
        compiler = Compiler()
        backend = os.environ['AKS_RESHAPE_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'singleton'
        for index, (shape, target) in enumerate((((1,), (1, 1)), ((1, 1), ()),
                                                  ((), (1,)), ((1, 1, 1), (1,)))):
            x, y = input_tensor('x', shape), input_tensor('y', shape)
            graph = Kernel('singleton', (x*y).reshape(target))
            schedule = Schedule(matrix_engine='sve', tile=(1, 64, 1))
            executable = compiler.build(graph, backend=backend, schedule=schedule)
            out = guarded_empty(target, 'f4')
            scratch = guarded_empty((executable.workspace_bytes,), 'u1')
            values = dict(x=np.full(shape, -.125, 'f4'), y=np.full(shape, .5, 'f4'))
            call = executable.native(compiler).prepare(**values, outputs=(out.array,),
                                                       workspace=scratch.array)
            for scalar in (-.125, 0., -0., np.inf, np.nan):
                values['x'].fill(scalar)
                with np.errstate(all='ignore'):
                    expected = graph.interpret(**values)[0]
                actual = call()[0]
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
                out.check(); scratch.check()
            path = root / str(index)
            export_bundle(executable, path)
            values['x'].fill(.25)
            with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                restored = load_bundle(path)
                np.testing.assert_array_equal(restored(**values)[0], graph.interpret(**values)[0])

    def test_native_replay_views_and_exports(self):
        from pathlib import Path
        from aks.runtime import Compiler
        from aks import export_bundle, load_bundle
        from aks.testing import guarded_empty
        compiler = Compiler()
        backend = os.environ['AKS_RESHAPE_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'reshape'
        root.mkdir(parents=True, exist_ok=True)
        records = []
        for kind in ('math', 'typed', 'predicate', 'arithmetic'):
            for shape in ((5, 12), (17, 128)):
                graph = fixture(kind, shape)
                schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1))
                with previous():
                    old = compiler.build(graph, backend=backend, schedule=schedule)
                new = compiler.build(graph, backend=backend, schedule=schedule)
                for layout in ('C', 'F', 'negative'):
                    x = np.array(np.linspace(-.75, .75, np.prod(shape), dtype='f4').reshape(shape), order='F' if layout == 'F' else 'C')
                    if layout == 'negative': x = x[::-1, ::-1]
                    guard = guarded_empty(graph.outputs[0].shape, 'f4')
                    scratch = guarded_empty((new.workspace_bytes,), 'u1')
                    calls = [old.native(compiler).prepare(x=x),
                             new.native(compiler).prepare(x=x, outputs=(guard.array,), workspace=scratch.array)]
                    for _ in range(2):
                        x *= .5
                        expected = graph.interpret(x=x)
                        for call in calls:
                            for actual, ref in zip(call(), expected):
                                np.testing.assert_allclose(actual, ref, rtol=5e-5, atol=3e-6)
                        guard.check()
                        scratch.check()
                    records.append(dict(kind=kind, shape=shape, layout=layout))
                path = root / (kind + '-' + str(shape[0]))
                export_bundle(new, path)
                with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                    restored = load_bundle(path)
                    for actual, expected in zip(restored(x=x), graph.interpret(x=x)):
                        np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=3e-6)
        import json
        (root / 'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2))
