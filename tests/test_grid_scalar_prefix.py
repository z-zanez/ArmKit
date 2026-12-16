"""Eager scalar sharing: legality, freshness, replay and legacy artifacts."""
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import (Buffer, Kernel, constant_table, input_tensor, kernel, load,
                 load_block, program_id, select, store_block)
from aks.grid_context import grid_scope
from aks.grid_scalar_prefix import extend, scalar_value
from aks.grid_shared_packing import plan
from aks.source_memory import buffer_input


def projection(x: Buffer, w: Buffer, z: Buffer, stats: Buffer, out: Buffer,
               choose, steps=4, mode='plain'):
    head, first = program_id(1), program_id(0) * 16
    width = x.shape[2]
    state = load_block(x, (head, first, 0), (1, 16, width)).reshape(16, width)
    maximum = constant_table((0.0,)).reshape(())
    for block in range(steps):
        values = load_block(stats, (head, block * 32, 0), (1, 32, width)).reshape(32, width)
        current = (values * values).sum(1).max()
        if mode == 'query':
            current = current + first.cast('f32')
        if mode == 'bad':
            unused = load(stats, 8 * 97 * width)
        if mode == 'mutable':
            store_block(stats, (head, block * 32, 0), values.reshape(1, 32, width))
        maximum = select(current > maximum, current, maximum)
    if choose:
        for step in range(3):
            weight = load_block(w, (head, step, 0, 0), (1, 1, width, width)).reshape(width, width)
            state = (state.cast('bf16') @ weight) * .125 + maximum * .0001
    else:
        for step in range(3):
            weight = load_block(z, (head, step, 0, 0), (1, 1, width, width)).reshape(width, width)
            state = (state.cast('bf16') @ weight) * .25 + maximum * .0002
    store_block(out, (head, first, 0), state.reshape(1, 16, width))


def lazy_projection(x: Buffer, w: Buffer, z: Buffer, stats: Buffer, out: Buffer, choose):
    head, first = program_id(1), program_id(0) * 16
    state = load_block(x, (head, first, 0), (1, 16, 31)).reshape(16, 31)
    if choose:
        maximum = constant_table((0.0,)).reshape(())
        for block in range(4):
            value = load_block(stats, (head, block * 32, 0), (1, 32, 31)).reshape(32, 31)
            maximum = maximum + (value * value).sum(1).max()
        for step in range(3):
            weight = load_block(w, (head, step, 0, 0), (1, 1, 31, 31)).reshape(31, 31)
            state = state.cast('bf16') @ weight + maximum
    else:
        for step in range(3):
            weight = load_block(z, (head, step, 0, 0), (1, 1, 31, 31)).reshape(31, 31)
            state = state.cast('bf16') @ weight
    store_block(out, (head, first, 0), state.reshape(1, 16, 31))


def two_scalar_states(stats: Buffer, out: Buffer):
    first = constant_table((0.0,)).reshape(())
    second = constant_table((1.0,)).reshape(())
    for block in range(4):
        values = load_block(stats, (block * 32, 0), (32, 31))
        current = (values * values).sum(1).max()
        first = first + current
        second = second * current
    store_block(out, (0,), (first + second).reshape(1))


def trace(fn=projection, **kwargs):
    with grid_scope((5, 8)):
        return kernel(fn).trace(buffer_input('x', (8, 67, 31)),
            buffer_input('w', (8, 3, 31, 31), 'bf16'),
            buffer_input('z', (8, 3, 31, 31), 'bf16'),
            buffer_input('stats', (8, 97, 31)), buffer_input('out', (8, 67, 31)),
            input_tensor('choose', (), 'bool'), **kwargs)


def scalar_records(graph, domain=(1,)):
    reads = plan(graph, (5, 8), floating=True)
    return [r for r in extend(graph, (5, 8), reads, domain) if r.scalar_index is not None]


class ScalarPrefixTests(unittest.TestCase):
    def test_eager_prefix_and_serialization(self):
        graph = trace()
        for item in (graph, Kernel.from_json(graph.to_json())):
            records = scalar_records(item)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].axes, (1,))
            self.assertEqual(records[0].grid, (8,))

    def test_proof_rejects_unshared_mutable_failing_and_multiple_state_cases(self):
        for mode in ('query', 'mutable', 'bad'):
            with self.subTest(mode=mode):
                self.assertEqual(scalar_records(trace(mode=mode)), [])

    def test_lazy_arithmetic_and_dynamic_trip_counts_remain_inline(self):
        self.assertEqual(scalar_records(trace(lazy_projection)), [])
        for steps in (0, -1, input_tensor('steps', (), 'i32')):
            self.assertEqual(scalar_records(trace(steps=steps)), [])

    def test_owner_local_only(self):
        self.assertEqual(scalar_records(trace(), ()), [])
        self.assertEqual(scalar_records(trace(), (0,)), [])

    def test_multiple_numeric_states_remain_inline(self):
        graph = kernel(two_scalar_states).trace(buffer_input('stats', (97, 31)), buffer_input('out', (1,)))
        roots = [n for n in graph.nodes if n.op == 'loop_result']
        self.assertTrue(roots)
        self.assertTrue(all(scalar_value(n) is None for n in roots))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class ScalarPrefixNativeTests(unittest.TestCase):
    def test_backends_fresh_inputs_special_values_and_versioned_replay(self):
        import numpy as np
        from aks import CpuTopology, FunctionBundle, bfloat16_dtype, jit
        from aks.grid_shared_launch import compile_shared_grid
        from aks.grid_shared_packing import lower
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty

        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'scalar-prefix'
        root.mkdir(parents=True, exist_ok=True)
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(110260)
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='single-numa'), compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                x = guarded_copy(rng.normal(0, .3, (8, 67, 31)).astype('f4'))
                weights = [guarded_copy(rng.normal(0, .1, (8, 3, 31, 31)).astype(bfloat16_dtype())) for _ in range(2)]
                stats = guarded_copy(rng.normal(0, .2, (8, 97, 31)).astype('f4'))
                out = guarded_empty(x.array.shape, 'f4')
                choose = np.array(True)
                args = (x.array, *(w.array for w in weights), stats.array, out.array, choose)
                with jit(projection, compiler=compiler, pool=pool, backend=backend) as fn:
                    ordinary = replace(fn[(5, 8)].compile(*args), _shared=None)
                    for enabled in (False, True):
                        stats.array[...] = rng.normal(0, .2, stats.array.shape).astype('f4')
                        layout = lower(ordinary.kernel, ordinary.core.schedule, pool.target, ordinary.grid,
                                       domain_workers=2, _scalar_prefixes=enabled)
                        self.assertEqual(sum(r.scalar_index is not None for r in layout.reads), int(enabled))
                        compiled = compile_shared_grid(ordinary, _plan=layout)
                        scratch = guarded_empty(compiled.workspace_bytes + 4, 'u1')
                        with ordinary.prepare(*args) as baseline, compiled.prepare(*args, workspace=scratch.array[4:]) as candidate:
                            for replay in range(3):
                                if replay == 2:
                                    stats.array.flat[:8] = [np.nan, np.inf, -np.inf, 0., -0., 1e-38, -1e-38, 1.]
                                for selected in (False, True):
                                    choose[...] = selected
                                    baseline(); expected = out.array.copy(); out.array.fill(np.nan)
                                    candidate()
                                    np.testing.assert_array_equal(expected.view('u4'), out.array.view('u4'))
                                if replay == 0:
                                    x.array[...] *= -.5
                                    stats.array[...] *= 2.
                                    for w in weights:
                                        w.array[...] = -w.array
                        path = compiled.export(root / f'bundle-{backend}-{int(enabled)}')
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('replay compiled')):
                            bundle = FunctionBundle(path)
                            self.assertEqual(bundle.manifest['shared_grid']['version'], 5 if enabled else 4)
                            with bundle.load(pool=pool) as loaded:
                                out.array.fill(np.nan); loaded(*args)
                                np.testing.assert_array_equal(expected.view('u4'), out.array.view('u4'))
                        if enabled:
                            manifest = Path(path) / 'function.json'
                            original = manifest.read_text()
                            data = json.loads(original)
                            data['shared_grid']['version'] = 4
                            try:
                                manifest.write_text(json.dumps(data))
                                with self.assertRaises(ValueError):
                                    FunctionBundle(path)
                            finally:
                                manifest.write_text(original)
                        for g in (x, *weights, stats, out, scratch):
                            g.check()


if __name__ == '__main__':
    unittest.main()
