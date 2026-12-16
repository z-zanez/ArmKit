"""Costly expression reuse across distinct full-demand consumers."""
from contextlib import nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, for_loop, input_tensor
from aks.region_reuse import shared_expressions


def recurrence(rows=17, width=33, operation='exp', dtype='bf16'):
    x = input_tensor('x', (rows, width))
    b = input_tensor('b', (width, width), dtype)
    count = input_tensor('count', (), 'i32')
    def body(i, state, weight):
        value = getattr(state * .01, operation)()
        return value.cast(dtype) @ weight + value.sum(1, keepdims=True) * .001
    return Kernel('shared_recurrence', for_loop(count, x, body, captures=(b,)))


class RegionReuseTests(unittest.TestCase):
    def test_masked_map_with_two_complete_consumers(self):
        from aks import select
        x = input_tensor('x', (17, 33))
        mapped = x.tanh()
        value = select(x > 0, mapped, 0.0)
        graph = Kernel('field', (value.sum(0), value.sum(1)))
        self.assertEqual(shared_expressions(graph.nodes, {}), {value})
        separate = Kernel('field', (value.sum(0), mapped.sum(1)))
        self.assertEqual(shared_expressions(separate.nodes, {}), {mapped})

    def test_masked_map_requires_completed_dependency(self):
        from aks import select
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        x = input_tensor('x', (17, 33))
        token = assertion(as_tensor(0, 'i32'), as_tensor(True, 'bool'), 'valid', 'mask')
        value = select(x > 0, after(token, x.tanh()), 0.0)
        graph = Kernel('field', (value.sum(0), value.sum(1)))
        nodes = tuple(n for n in graph.nodes if n is not token)
        self.assertFalse(shared_expressions(nodes, {}))
        self.assertEqual(shared_expressions(nodes, {}, evaluated=(token,)), {value})

    def test_vector_sized_profitability_floor(self):
        for lanes in (4, 8, 16, 64):
            for size in (1, 2, lanes - 1, lanes, lanes + 1):
                p = input_tensor('x', (1, size)).exp()
                graph = Kernel('small', (p.sum(0), p.sum(1)))
                self.assertEqual(bool(shared_expressions(graph.nodes, {}, min_elements=lanes)),
                                 size >= lanes)

    def test_generated_code_removes_duplicate_math(self):
        from aks.arm import lower_sme
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        graph = recurrence()
        schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard',
                            workspace_reuse=True, state_rotation=True)
        with patch('aks.region_reuse.shared_expressions', return_value=frozenset()):
            before = lower_sme(graph, schedule, TARGET)
        after = lower_sme(graph, schedule, TARGET)
        count = lambda program: sum(i.op == 'arm_fexpa' for i in walk(program.body))
        self.assertGreater(count(before), count(after))
        self.assertGreater(count(after), 0)

    def test_matrix_and_reduction_share_costly_value(self):
        x = input_tensor('x', (17, 33))
        b = input_tensor('b', (33, 19), 'bf16')
        for operation in ('exp', 'log', 'sin', 'cos', 'tanh'):
            p = getattr(x, operation)()
            graph = Kernel('shared', (p.sum(1), p.cast('bf16') @ b))
            self.assertEqual(shared_expressions(graph.nodes, {}), {p})
            self.assertFalse(shared_expressions(graph.nodes, {}, byte_limit=64))
            self.assertFalse(shared_expressions(graph.nodes, {}, exclude=(p,)))
            self.assertFalse(shared_expressions(graph.nodes, {p: (0, 'f32')}))

    def test_fused_reductions_are_one_scan(self):
        p = input_tensor('x', (17, 33)).exp()
        graph = Kernel('fused', (p.sum(1), p.max(1)))
        self.assertFalse(shared_expressions(graph.nodes, {}))
        graph = Kernel('different_axes', (p.sum(1), p.sum(0)))
        self.assertEqual(shared_expressions(graph.nodes, {}), {p})

    def test_nested_values_do_not_create_useless_caches(self):
        inner = input_tensor('x', (17, 33)).sin()
        outer = inner.exp()
        graph = Kernel('nested', (outer.sum(1), outer.sum(0)))
        self.assertEqual(shared_expressions(graph.nodes, {}), {outer})

    def test_no_partial_or_unavailable_dependency_speculation(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        x = input_tensor('x', (17, 33))
        token = assertion(as_tensor(0, 'i32'), as_tensor(True, 'bool'), 'check', 'reuse')
        for value in (after(token, x).exp(),):
            graph = Kernel('guarded', (value.sum(1), value.sum(0)))
            self.assertEqual(shared_expressions(graph.nodes, {}), {value})
            absent = tuple(n for n in graph.nodes if n is not token)
            self.assertFalse(shared_expressions(absent, {}))
            self.assertEqual(shared_expressions(absent, {}, evaluated=(token,)), {value})
        p = x.exp()
        guarded = after(token, p)
        graph = Kernel('not_hoisted', (guarded.sum(1), guarded.sum(0)))
        self.assertEqual(shared_expressions(graph.nodes, {}), {p})
        from aks.region_reuse import shared_placements
        from aks.sve_reduction_group import reduction_groups
        placements = shared_placements(graph.nodes, reduction_groups(graph.nodes, {}), {p}, {})
        self.assertEqual(tuple(placements), (graph.outputs[0],))
        p = x.exp()
        graph = Kernel('one_scan', p.sum(1))
        self.assertFalse(shared_expressions(graph.nodes, {}))
        graph = Kernel('partial', (p[:, :2].sum(1), p[:, :3].sum(1)))
        self.assertFalse(shared_expressions(graph.nodes, {}))

    def test_zero_extent_does_not_reserve_cache(self):
        p = input_tensor('x', (0, 33)).exp()
        graph = Kernel('empty', (p.sum(0), p.sum(1)))
        self.assertFalse(shared_expressions(graph.nodes, {}))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeRegionReuseTests(unittest.TestCase):
    def test_recurrence_tails_zero_trips_fresh_inputs_and_aot(self):
        import numpy as np
        from aks import OperatorBundle, export_bundle, bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'expression-reuse'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(20261024)
        for backend in ('c', 'llvm'):
            for dtype in ('bf16', 'f32'):
                for operation in ('exp', 'sin'):
                    graph = recurrence(operation=operation, dtype=dtype)
                    schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard' if dtype == 'bf16' else 'strict',
                                        workspace_reuse=True, state_rotation=True)
                    executables = []
                    for enabled in (False, True):
                        context = nullcontext() if enabled else patch(
                            'aks.region_reuse.shared_expressions', return_value=frozenset())
                        with context:
                            executable = compiler.build(graph, backend=backend, schedule=schedule)
                        path = root / f'{backend}-{dtype}-{operation}-{enabled}'
                        export_bundle(executable, path)
                        executables.append(OperatorBundle(path).load())
                    inputs = dict(x=guarded_copy(rng.normal(0, .2, (17, 33)).astype('f4')),
                                  b=guarded_copy(rng.normal(0, .01, (33, 33)).astype(
                                      bfloat16_dtype() if dtype == 'bf16' else 'f4')),
                                  count=guarded_copy(np.array(0, 'i4')))
                    arrays = {key: value.array for key, value in inputs.items()}
                    outputs = [guarded_empty((17, 33), 'f4') for _ in executables]
                    scratch = [guarded_empty((e.workspace_bytes,), 'u1') for e in executables]
                    calls = [e.prepare(**arrays, outputs=(o.array,), workspace=s.array)
                             for e, o, s in zip(executables, outputs, scratch)]
                    for count in (0, 1, 3, 2):
                        arrays['count'][...] = count
                        arrays['x'][...] = rng.normal(0, .2, (17, 33))
                        arrays['b'][...] *= .9
                        for call in calls: call()
                        np.testing.assert_array_equal(outputs[0].array, outputs[1].array)
                        expected = arrays['x'].astype('f8')
                        for _ in range(count):
                            value = getattr(np, operation)(expected * .01)
                            product = value.astype(arrays['b'].dtype).astype('f8') @ arrays['b'].astype('f8')
                            expected = product + value.sum(1, keepdims=True)*.001
                        np.testing.assert_allclose(outputs[1].array, expected, rtol=.005, atol=2e-5)
                        for value in (*inputs.values(), *outputs, *scratch): value.check()


if __name__ == '__main__':
    unittest.main()
