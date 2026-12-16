"""Complete consumers fill shared expressions without a separate traversal."""
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Buffer, Kernel, Schedule, for_loop, input_tensor, kernel, load_block, store_block
from aks.consumer_materialization import complete_vector_use
from aks.source_memory import buffer_input
from test_auto_schedule import TARGET
from test_region_sme import walk


@contextmanager
def unfused():
    with patch('aks.consumer_materialization.lower_consumer', return_value=None), patch(
            'aks.consumer_materialization.consumer_groups', side_effect=lambda groups, *args, **kwargs: groups):
        yield


def recurrence(dtype='bf16', side=0, transposed=False, rows=17, width=33):
    x = input_tensor('x', (rows, width))
    count = input_tensor('count', (), 'i32')
    shape = (rows, rows) if side else (width, width)
    b = input_tensor('b', shape, dtype)
    def body(i, state, weight):
        p = (state * .01).exp()
        options = {'rounding': 'trunc', 'saturate': True} if dtype == 'i8' else {}
        operand = p.T.cast(dtype, **options).T if transposed else p.cast(dtype, **options)
        product = weight @ operand if side else operand @ weight
        if dtype == 'i8': product = product.cast('f32')
        return product + p.sum(1, keepdims=True) * .001
    return Kernel('consumer_matrix', for_loop(count, x, body, captures=(b,)))


def reduction_graph(axis=1, op='sum', transpose=False, singleton=False, nested=False):
    x = input_tensor('x', (17, 33))
    count = input_tensor('count', (), 'i32')
    def body(i, state):
        p = (state * .01).sin().exp() if nested else (state * .01).exp()
        value = p.T if transpose else p
        if singleton:
            value = value.reshape(1, *value.shape)
        first = getattr(value, op)(axis + int(singleton), keepdims=True)
        if singleton:
            first = first.reshape(*first.shape[1:])
        if transpose:
            first = first.T
        return first * .001 + p.sum(1 if transpose else 1-axis, keepdims=True) * .001
    return Kernel('consumer_reduction', for_loop(count, x, body))


def ordered(a: Buffer, output: Buffer, count, limit, enabled):
    remaining = count
    while remaining > 0:
        if enabled:
            assert remaining <= limit, 'consumer bound'
            value = load_block(a, (0, 0), (17, 33))
            store_block(a, (0, 0), 0, block_shape=(17, 33))
            p = (value * .01).exp()
            store_block(output, (0, 0), p.sum(0, keepdims=True) + p.sum(1, keepdims=True))
        remaining = remaining - 1


class ConsumerMaterializationTests(unittest.TestCase):
    def test_large_uncached_column_sum_precedes_matrix(self):
        from aks.consumer_materialization import consumer_groups
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        p = input_tensor('x', (257, 65)).exp()
        w = input_tensor('w', (257, 19))
        product = p.T @ w
        total = p.sum(0, order='reassociated')
        groups = ((product,), (total,))
        self.assertEqual(consumer_groups(groups, (), {}), tuple(reversed(groups)))
        for options in ({'once': (total,)}, {'once': (p,)}):
            self.assertEqual(consumer_groups(groups, (), {}, **options), groups)
        self.assertEqual(consumer_groups(groups, (), {p: (0, 'f32')}), groups)
        ordered = p.sum(0, order='ordered')
        self.assertEqual(consumer_groups(((product,), (ordered,)), (), {}),
                         ((product,), (ordered,)))
        small = input_tensor('small', (33, 17)).exp()
        groups_small = ((small.T @ input_tensor('v', (33, 19)),),
                        (small.sum(0, order='reassociated'),))
        self.assertEqual(consumer_groups(groups_small, (), {}), groups_small)
        token = assertion(as_tensor(0, 'i32'), as_tensor(True, 'bool'), 'order', 'large')
        effect_groups = ((product,), (token,), (total,))
        self.assertEqual(consumer_groups(effect_groups, (), {}), effect_groups)
        dependent_token = assertion(as_tensor(0, 'i32'), product.sum(0).sum(0) > 0,
                                    'matrix dependency', 'large')
        dependent = after(dependent_token, p).sum(0, order='reassociated')
        dependent_groups = ((product,), (dependent,))
        self.assertEqual(consumer_groups(dependent_groups, (), {}), dependent_groups)
        wrapped = after(as_tensor(0, 'i32'), p).sum(0, order='reassociated')
        self.assertEqual(consumer_groups(((product,), (wrapped,)), (), {}),
                         ((wrapped,), (product,)))

    def test_consumer_order_preserves_dependencies_effects_and_once(self):
        from aks.assertions import assertion
        from aks.ir import as_tensor
        from aks.consumer_materialization import consumer_groups
        p = input_tensor('x', (17, 33)).exp()
        b = input_tensor('b', (33, 17), 'bf16')
        product = p.cast('bf16') @ b
        reduction = p.sum(1)
        groups = ((product,), (reduction,))
        self.assertEqual(consumer_groups(groups, {p}, {}), tuple(reversed(groups)))
        self.assertEqual(consumer_groups(groups, {p}, {}, once=(reduction,)), groups)
        state = input_tensor('state', (17, 1))
        groups = ((product,), (state,), (reduction,))
        self.assertEqual(consumer_groups(groups, {p}, {state: (0, 'f32')}),
                         ((reduction,), (product,), (state,)))
        dependent = product.sum(1)
        groups = ((product,), (dependent,))
        self.assertEqual(consumer_groups(groups, {p}, {product: (0, 'f32')}), groups)
        token = assertion(as_tensor(0, 'i32'), as_tensor(True, 'bool'), 'keep order', 'consumer')
        groups = ((product,), (token,), (reduction,))
        self.assertEqual(consumer_groups(groups, {p}, {}), groups)
        partial = p[:1].sum(1)
        groups = ((product,), (partial,))
        self.assertEqual(consumer_groups(groups, {p}, {}), groups)
        vertical = p.sum(0)
        groups = ((product,), (vertical,))
        self.assertEqual(consumer_groups(groups, {p}, {}), groups)

    def test_complete_paths_and_scalar_fallbacks(self):
        p = input_tensor('x', (17, 33)).exp()
        for value in (p, p.T, p.reshape(1, 17, 33), p.cast('bf16'), p+p):
            self.assertEqual(complete_vector_use(value, p, {}), (True, True))
        for value in (p[:1], p.reshape(33, 17), p.cast('i32', rounding='trunc', saturate=True).cast('bf16'),
                      p.reshape(1, 17, 33).broadcast_to(2, 17, 33)):
            self.assertEqual(complete_vector_use(value, p, {}), (True, False))
        view = p.T
        self.assertEqual(complete_vector_use(view, p, {view: (0, 'f32')}), (False, True))

    def test_lowering_removes_separate_cache_traversal(self):
        from aks.arm import lower_sme, lower_sve
        for graph, lower, schedule in (
            (recurrence(), lower_sme, Schedule(matrix_engine='sme', bf16_mode='sme-standard')),
            (reduction_graph(), lower_sve, Schedule(matrix_engine='sve', tile=(1, 16, 1)))):
            with unfused():
                before = lower(graph, schedule, TARGET)
            after = lower(graph, schedule, TARGET)
            loops = lambda p: sum(i.op == 'for' for i in walk(p.body))
            self.assertLess(loops(after), loops(before))
            self.assertLessEqual(after.workspace_bytes, before.workspace_bytes)

    def test_fallback_for_unsupported_consumers(self):
        from aks.consumer_materialization import lower_consumer
        from aks.sve_reduction import SVEReductionLowerer
        p = input_tensor('x', (17, 33)).exp()
        graph = Kernel('fallback', p.sum(1))
        driver = SVEReductionLowerer(graph, Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
        self.assertIsNone(lower_consumer(driver, graph.outputs, (p,), once=graph.outputs))
        self.assertIsNone(lower_consumer(driver, (p.cumsum(1),), (p,)))
        b = input_tensor('b', (33, 17), 'bf16')
        self.assertIsNone(lower_consumer(driver, (p.cast('bf16') @ b,), (p,)))

    def test_vector_grouping_is_not_changed_by_transposed_fill(self):
        from aks.consumer_materialization import row_major_use
        p = input_tensor('x', (17, 33)).exp()
        self.assertTrue(row_major_use(p.cast('bf16'), p, {}))
        self.assertTrue(row_major_use(p.reshape(1, 17, 33), p, {}))
        self.assertFalse(row_major_use(p.T, p, {}))
        self.assertFalse(row_major_use(p.reshape(17, 33, 1), p, {}))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeConsumerMaterializationTests(unittest.TestCase):
    def test_direct_right_operand_grouped_scans_and_singleton_axis(self):
        import numpy as np
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'consumer-extra'
        compiler = Compiler(cache_dir=root / 'cache')
        for backend in ('llvm', 'c'):
            for kind in ('right', 'group', 'singleton'):
                shape = (17, 1 if kind == 'singleton' else 33)
                x = input_tensor('x', shape)
                count = input_tensor('count', (), 'i32')
                b = input_tensor('b', (17, 17), 'bf16')
                if kind == 'right':
                    def body(i, state, weight):
                        p = (state * .01).exp()
                        return weight @ p.cast('bf16') + p.sum(0, keepdims=True)*.001
                    graph = Kernel('direct_right', for_loop(count, x, body, captures=(b,)))
                    schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard', workspace_reuse=True)
                else:
                    def body(i, state):
                        p = (state * .01).exp()
                        return (p.sum(1, keepdims=True) + p.max(1, keepdims=True))* .001 + p.sum(0, keepdims=True)* .001
                    graph = Kernel('grouped_scan', for_loop(count, x, body))
                    schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True)
                pair = []
                for enabled in (False, True):
                    with nullcontext() if enabled else unfused():
                        pair.append(compiler.build(graph, backend=backend, schedule=schedule))
                arrays = dict(x=np.linspace(-.2, .2, np.prod(shape), dtype='f4').reshape(shape),
                              count=np.array(1, 'i4'))
                if kind == 'right': arrays['b'] = np.eye(17).astype(bfloat16_dtype())
                out = [np.empty(shape, 'f4') for _ in pair]
                calls = [e.prepare(**arrays, outputs=(o,)) for e, o in zip(pair, out)]
                for trips in (1, 2, 0):
                    arrays['count'][...] = trips
                    for call in calls: call()
                    np.testing.assert_array_equal(*out)
                    expected = arrays['x'].astype('f8')
                    for _ in range(trips):
                        p = np.exp(expected*.01)
                        if kind == 'right':
                            expected = p.astype(bfloat16_dtype()).astype('f8') + p.sum(0, keepdims=True)*.001
                        else:
                            expected = (p.sum(1, keepdims=True)+p.max(1, keepdims=True))*.001+p.sum(0, keepdims=True)*.001
                        expected = expected.astype('f4').astype('f8')
                    np.testing.assert_allclose(out[1], expected, rtol=.005, atol=1e-7)
                    arrays['x'][...] *= .8

    def test_both_backends_reductions_views_and_nested_values(self):
        import numpy as np
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'consumer-reductions'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(20261024)
        for backend in ('llvm', 'c'):
            for axis, op, transpose, singleton, nested in (
                (0, 'sum', False, False, False), (1, 'sum', False, False, False),
                (0, 'max', False, False, False), (1, 'min', False, False, False),
                (1, 'sum', True, False, False), (1, 'sum', False, True, False),
                (1, 'sum', False, False, True)):
                graph = reduction_graph(axis, op, transpose, singleton, nested)
                schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1),
                                    workspace_reuse=True, state_rotation=True)
                pair = []
                for enabled in (False, True):
                    with nullcontext() if enabled else unfused():
                        pair.append(compiler.build(graph, backend=backend, schedule=schedule))
                x = guarded_copy(rng.normal(0, .2, (17, 33)).astype('f4'))
                count = guarded_copy(np.array(0, 'i4'))
                out = [guarded_empty((17, 33), 'f4') for _ in pair]
                scratch = [guarded_empty((e.workspace_bytes,), 'u1') for e in pair]
                calls = [e.prepare(x=x.array, count=count.array, outputs=(o.array,), workspace=s.array)
                         for e, o, s in zip(pair, out, scratch)]
                for trips in (0, 1, 3, 2):
                    x.array[...] = rng.normal(0, .2, x.array.shape)
                    count.array[...] = trips
                    for call in calls: call()
                    np.testing.assert_array_equal(out[0].array, out[1].array)
                    expected = x.array.astype('f8')
                    for _ in range(trips):
                        p = np.exp(np.sin(expected*.01) if nested else expected*.01)
                        value = p.T if transpose else p
                        first = getattr(np, op)(value, axis=axis, keepdims=True)
                        if transpose: first = first.T
                        expected = (first*.001 + p.sum(axis=1 if transpose else 1-axis, keepdims=True)*.001).astype('f4').astype('f8')
                    np.testing.assert_allclose(out[1].array, expected, rtol=3e-6, atol=1e-7)
                    for array in (x, count, *out, *scratch): array.check()

    def test_matrix_first_both_operands_precisions_and_exports(self):
        import numpy as np
        from aks import OperatorBundle, export_bundle, bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'consumer-matrices'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(20261024)
        for backend in ('llvm', 'c'):
            for dtype in ('bf16', 'f16', 'i8'):
                for side in (0, 1):
                    graph = recurrence(dtype, side, transposed=True)
                    schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard' if dtype == 'bf16' else 'strict',
                                        workspace_reuse=True, state_rotation=True)
                    pair = []
                    for enabled in (False, True):
                        with nullcontext() if enabled else unfused():
                            executable = compiler.build(graph, backend=backend, schedule=schedule)
                        directory = root / f'{backend}-{dtype}-{side}-{enabled}'
                        export_bundle(executable, directory)
                        pair.append(OperatorBundle(directory).load())
                    x = guarded_copy(rng.normal(0, .2, (17, 33)).astype('f4'))
                    btype = bfloat16_dtype() if dtype == 'bf16' else ('f2' if dtype == 'f16' else 'i1')
                    size = 17 if side else 33
                    b = guarded_copy(rng.normal(0, .01, (size, size)).astype(btype))
                    if dtype == 'i8': b.array[...] = rng.integers(-1, 2, b.array.shape)
                    count = guarded_copy(np.array(0, 'i4'))
                    out = [guarded_empty((17, 33), 'f4') for _ in pair]
                    scratch = [guarded_empty((e.workspace_bytes,), 'u1') for e in pair]
                    calls = [e.prepare(x=x.array, b=b.array, count=count.array, outputs=(o.array,), workspace=s.array)
                             for e, o, s in zip(pair, out, scratch)]
                    for trips in (0, 1, 3, 2):
                        x.array[...] = rng.normal(0, .2, x.array.shape)
                        count.array[...] = trips
                        for call in calls: call()
                        np.testing.assert_array_equal(out[0].array, out[1].array)
                        for array in (x, b, count, *out, *scratch): array.check()

    def test_ordered_effects_conditional_while_and_assertions(self):
        import numpy as np
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'consumer-effects'
        compiler = Compiler(cache_dir=root / 'cache')
        graph = kernel(ordered).trace(buffer_input('a', (17, 33)), buffer_input('output', (17, 33)),
            input_tensor('count', (), 'i32'), input_tensor('limit', (), 'i32'), input_tensor('enabled', (), 'bool'))
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True)
        for backend in ('llvm', 'c'):
            executable = compiler.build(graph, backend=backend, schedule=schedule)
            for enabled, count in ((False, 2), (True, 0), (True, 1), (True, 2)):
                a, output = np.full((17, 33), .5, 'f4'), np.full((17, 33), -1, 'f4')
                call = executable.prepare(a=a, output=output, count=np.array(count, 'i4'),
                    limit=np.array(2, 'i4'), enabled=np.array(enabled, '?'))
                call()
                if enabled and count:
                    expected = 50*np.exp(.005) if count == 1 else 50
                    np.testing.assert_allclose(output, expected, rtol=2e-6)
                    np.testing.assert_array_equal(a, 0)
                else:
                    np.testing.assert_array_equal(output, -1)
                    np.testing.assert_array_equal(a, .5)
            a, output = np.full((17, 33), .5, 'f4'), np.full((17, 33), -1, 'f4')
            call = executable.prepare(a=a, output=output, count=np.array(1, 'i4'),
                limit=np.array(0, 'i4'), enabled=np.array(True, '?'))
            with self.assertRaises(Exception): call()
            np.testing.assert_array_equal(a, .5)
            np.testing.assert_array_equal(output, -1)


if __name__ == '__main__':
    unittest.main()
