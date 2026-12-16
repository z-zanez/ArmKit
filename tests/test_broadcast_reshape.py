"""Linear layout demands retain the source coordinates of broadcast leaves."""
import os
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor, kernel, program_id, select
from aks.reshape_propagation import propagate_reshapes
from aks.transforms import common_subexpressions
from test_reshape_propagation import previous


@kernel
def source_block(x, bias):
    return ((x + bias) * .25).exp().reshape(x.shape[1] // 4, x.shape[0] * 4)


def grid_block(x, bias):
    return source_block(x, bias) + program_id(0).cast('f32')


def fixture(kind='math', shape=(17, 128), broadcast='column'):
    x = input_tensor('x', shape)
    bias_shape = (shape[1],) if broadcast == 'column' else (shape[0], 1)
    bias = input_tensor('bias', bias_shape)
    value = x + bias
    if kind == 'math': value = (value * .25).exp()
    elif kind == 'typed': value = value.cast('f16').cast('f32') * .5
    elif kind == 'predicate': value = select(x > bias, value * .5, value - .25)
    elif kind == 'arithmetic': value = ((value + .25) * (value - .25)).abs()
    else: raise ValueError(kind)
    return Kernel('broadcast_reshape_' + kind, value.reshape(shape[1] // 4, shape[0] * 4))


def arrays(shape, broadcast, layout='C'):
    x = np.linspace(-.75, .75, np.prod(shape), dtype='f4').reshape(shape)
    x = np.array(x, order='F' if layout == 'F' else 'C')
    bias = np.linspace(-.2, .2, shape[1] if broadcast == 'column' else shape[0], dtype='f4')
    if broadcast == 'row': bias = bias[:, None]
    if layout == 'negative':
        x, bias = x[::-1, ::-1], bias[::-1]
    return dict(x=x, bias=bias)


class BroadcastReshapeTests(unittest.TestCase):
    def test_arithmetic_casts_predicates_both_broadcast_directions(self):
        for shape in ((3, 8), (5, 12), (17, 128)):
            for broadcast in ('row', 'column'):
                for kind in ('math', 'typed', 'predicate', 'arithmetic'):
                    graph = fixture(kind, shape, broadcast)
                    original = graph.to_json()
                    rewritten = common_subexpressions(graph)
                    self.assertNotEqual(rewritten.outputs[0].op, 'reshape')
                    self.assertEqual(sum(n.op == 'exp' for n in graph.nodes),
                                     sum(n.op == 'exp' for n in rewritten.nodes))
                    self.assertIs(common_subexpressions(rewritten), rewritten)
                    self.assertEqual(graph.to_json(), original)
                    Kernel.from_json(rewritten.to_json())
                    for layout in ('C', 'F', 'negative'):
                        data = arrays(shape, broadcast, layout)
                        data['x'].flat[:4] = [-0., 0., np.nan, np.inf]
                        with np.errstate(all='ignore'):
                            expected = graph.interpret(**data)[0]
                            actual = rewritten.interpret(**data)[0]
                        np.testing.assert_array_equal(actual, expected)
                        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))

    def test_multiple_broadcast_axes_and_masks(self):
        rng = np.random.default_rng(87)
        for source, target, shapes in (
                ((2, 3, 4), (6, 4), ((1, 3, 1), (4,))),
                ((2, 3, 4), (4, 6), ((2, 1, 1), (3, 1))),
                ((3, 4), (2, 2, 3), ((3, 1), (1, 4))),
                ((2, 1, 3, 4), (4, 6), ((2, 1, 1, 1), (3, 1)))):
            x = input_tensor('x', source, 'i32')
            a, b = (input_tensor(name, shape, 'i32') for name, shape in zip(('a', 'b'), shapes))
            value = select(x > a, (x ^ b) + a, (x - a) * b)
            graph = Kernel('axes', value.reshape(target))
            rewritten = common_subexpressions(graph)
            self.assertNotEqual(rewritten.outputs[0].op, 'reshape')
            data = {n.attr('name'): rng.integers(-10, 10, n.shape, dtype='i4') for n in graph.inputs}
            np.testing.assert_array_equal(graph.interpret(**data)[0], rewritten.interpret(**data)[0])

    def test_shared_computation_reduction_effects_and_empty_remain_boundaries(self):
        x, b = input_tensor('x', (3, 8)), input_tensor('b', (8,))
        value = (x + b).exp()
        from aks.assertions import after
        effect = after(input_tensor('token', (), 'i32'), x)
        for graph in (Kernel('shared', (value, value.reshape(6, 4))),
                      Kernel('computed_bias', (x + b.exp()).reshape(6, 4)),
                      Kernel('reduction', (x + x.sum(0)).reshape(6, 4)),
                      Kernel('effect', (effect + b).reshape(6, 4)),
                      Kernel('empty', (input_tensor('z', (0, 8)) + b).reshape(0, 4))):
            self.assertIs(propagate_reshapes(graph), graph)

    def test_both_backends_expose_vector_arithmetic_and_keep_workspace_bounded(self):
        from test_auto_schedule import TARGET, offline_compiler
        from aks.arm import lower_sve
        compiler = offline_compiler()
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1))
        for broadcast in ('row', 'column'):
            graph = fixture(broadcast=broadcast)
            for backend in ('c', 'llvm'):
                with previous(): before = compiler._source(graph, backend, schedule, TARGET)
                after = compiler._source(graph, backend, schedule, TARGET)
                self.assertNotEqual(before[0], after[0])
                self.assertLessEqual(after[2]['workspace_bytes'], before[2]['workspace_bytes'])
            def operations(body):
                return [op for ins in body for op in (ins.op, *operations(ins.body))]
            with previous(): before = lower_sve(graph, schedule, TARGET)
            after = lower_sve(graph, schedule, TARGET)
            self.assertIn('exp', operations(before.body))
            self.assertNotIn('exp', operations(after.body))
            self.assertIn('arm_fexpa', operations(after.body))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeBroadcastReshapeTests(unittest.TestCase):
    def test_source_default_grid_and_deployment(self):
        from pathlib import Path
        from unittest.mock import patch
        from aks import jit, load_function
        from aks.pool import NativePool
        from aks.runtime import Compiler
        backend = os.environ['AKS_BROADCAST_RESHAPE_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'source-broadcast-reshape'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'cache')
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for use_grid in (False, True):
                data = arrays((17, 128), 'column', 'negative')
                with jit(grid_block if use_grid else source_block, compiler=compiler,
                         pool=pool, backend=backend) as fn:
                    entry = fn[2] if use_grid else fn
                    with entry.prepare(**data) as call:
                        for _ in range(2):
                            expected = np.exp((data['x'] + data['bias']) * np.float32(.25)).reshape(32, 68)
                            if use_grid: expected = expected[None] + np.arange(2, dtype='f4')[:, None, None]
                            np.testing.assert_allclose(call(), expected, rtol=5e-5, atol=3e-6)
                            data['x'] *= .5
                        path = call.export(root / str(use_grid))
                    with patch.object(Compiler, 'build', side_effect=AssertionError('reload compiled')):
                        with load_function(path, pool=pool if use_grid else None) as loaded:
                            expected = np.exp((data['x'] + data['bias']) * np.float32(.25)).reshape(32, 68)
                            if use_grid: expected = expected[None] + np.arange(2, dtype='f4')[:, None, None]
                            np.testing.assert_allclose(loaded(**data), expected, rtol=5e-5, atol=3e-6)

    def test_views_tail_replay_guards_and_exports(self):
        import json
        from pathlib import Path
        from unittest.mock import patch
        from aks.runtime import Compiler
        from aks import export_bundle, load_bundle
        from aks.testing import guarded_empty
        backend = os.environ['AKS_BROADCAST_RESHAPE_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'broadcast-reshape'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'cache')
        records = []
        for kind in ('math', 'typed', 'predicate', 'arithmetic'):
            for shape in ((5, 12), (17, 128)):
                for broadcast in ('row', 'column'):
                    graph = fixture(kind, shape, broadcast)
                    schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1))
                    with previous(): old = compiler.build(graph, backend=backend, schedule=schedule)
                    new = compiler.build(graph, backend=backend, schedule=schedule)
                    for layout in ('C', 'F', 'negative'):
                        data = arrays(shape, broadcast, layout)
                        guard = guarded_empty(graph.outputs[0].shape, 'f4')
                        scratch = guarded_empty((new.workspace_bytes,), 'u1')
                        calls = [old.native(compiler).prepare(**data),
                                 new.native(compiler).prepare(**data, outputs=(guard.array,), workspace=scratch.array)]
                        for _ in range(2):
                            data['x'] *= .5
                            expected = graph.interpret(**data)
                            for call in calls:
                                for actual, ref in zip(call(), expected):
                                    np.testing.assert_allclose(actual, ref, rtol=5e-5, atol=3e-6)
                            guard.check()
                            scratch.check()
                        records.append(dict(kind=kind, shape=shape, broadcast=broadcast, layout=layout))
                    path = root / (kind + '-' + str(shape[0]) + '-' + broadcast)
                    export_bundle(new, path)
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                        restored = load_bundle(path)
                        for actual, expected in zip(restored(**data), graph.interpret(**data)):
                            np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=3e-6)
        (root / 'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2))


if __name__ == '__main__': unittest.main()
