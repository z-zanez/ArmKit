"""Shared preparation aliases require equal values, bindings and physical IR."""
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Buffer, constant_table, input_tensor, kernel, load_block, program_id, select, store_block
from aks.grid_context import grid_scope
from aks.grid_shared_packing import lower
from aks.source_memory import buffer_input


def projection(x: Buffer, w: Buffer, z: Buffer, stats: Buffer, out: Buffer,
               choose, mode='same'):
    head, first = program_id(1), program_id(0) * 16
    state = load_block(x, (head, first, 0), (1, 16, 31)).reshape(16, 31)
    maximum = constant_table((0.0,)).reshape(())
    for block in range(4):
        values = load_block(stats, (head, block * 32, 0), (1, 32, 31)).reshape(32, 31)
        current = (values * values).sum(1).max()
        maximum = select(current > maximum, current, maximum)
    if choose:
        for step in range(3):
            weight = load_block(w, (head, step, 0, 0), (1, 1, 31, 31)).reshape(31, 31)
            state = (state.cast('bf16') @ weight) * .125 + maximum * .0001
    else:
        for step in range(3):
            if mode == 'different-input':
                weight = load_block(z, (head, step, 0, 0), (1, 1, 31, 31)).reshape(31, 31)
            elif mode == 'different-index':
                weight = load_block(w, (head, 2-step, 0, 0), (1, 1, 31, 31)).reshape(31, 31)
            else:
                weight = load_block(w, (head, step, 0, 0), (1, 1, 31, 31)).reshape(31, 31)
            if mode == 'transpose':
                weight = weight.T
            state = (state.cast('bf16') @ weight) * .25 + maximum * .0002
    store_block(out, (head, first, 0), state.reshape(1, 16, 31))


def trace(mode='same'):
    with grid_scope((5, 8)):
        return kernel(projection).trace(buffer_input('x', (8, 67, 31)),
            buffer_input('w', (8, 3, 31, 31), 'bf16'), buffer_input('z', (8, 3, 31, 31), 'bf16'),
            buffer_input('stats', (8, 97, 31)), buffer_input('out', (8, 67, 31)),
            input_tensor('choose', (), 'bool'), mode=mode)


class PreparationReuseTests(unittest.TestCase):
    def test_equal_branch_preparations_share_one_physical_allocation(self):
        from aks import Kernel
        from test_auto_schedule import TARGET
        from test_region_sme_packed import schedule_for
        graph = trace()
        for item in (graph, Kernel.from_json(graph.to_json())):
            before = lower(item, schedule_for('bf16'), TARGET, (5, 8), domain_workers=2,
                           _coalesce_preparations=False)
            after = lower(item, schedule_for('bf16'), TARGET, (5, 8), domain_workers=2)
            self.assertEqual(len(before.reads), 3)
            self.assertEqual(len(after.reads), 2)
            self.assertTrue(after.coalesced)
            self.assertLess(after.domain_bytes, before.domain_bytes)
            self.assertEqual(before.computation.workspace_bytes, after.computation.workspace_bytes)

    def test_source_binding_index_and_layout_differences_do_not_alias(self):
        from test_auto_schedule import TARGET
        from test_region_sme_packed import schedule_for
        for mode in ('different-input', 'different-index', 'transpose'):
            with self.subTest(mode=mode):
                result = lower(trace(mode), schedule_for('bf16'), TARGET, (5, 8), domain_workers=2)
                self.assertIsNotNone(result)
                self.assertEqual(len(result.reads), 3)
                self.assertFalse(result.coalesced)

    def test_global_layout_retains_legacy_preparation_plan(self):
        from test_auto_schedule import TARGET
        from test_region_sme_packed import schedule_for
        result = lower(trace(), schedule_for('bf16'), TARGET, (5, 8))
        self.assertIsNotNone(result)
        self.assertFalse(result.coalesced)
        self.assertEqual(len(result.reads), 2)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class PreparationReuseNativeTests(unittest.TestCase):
    def test_branches_freshness_guards_and_versioned_bundle_replay(self):
        import numpy as np
        from aks import CpuTopology, FunctionBundle, bfloat16_dtype, jit
        from aks.grid_shared_launch import compile_shared_grid
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty

        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'preparation-reuse'
        root.mkdir(parents=True, exist_ok=True)
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(110271)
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
                        layout = lower(ordinary.kernel, ordinary.core.schedule, pool.target, ordinary.grid,
                                       domain_workers=2, _coalesce_preparations=enabled)
                        self.assertEqual(len(layout.reads), 2 if enabled else 3)
                        self.assertEqual(layout.coalesced, enabled)
                        compiled = compile_shared_grid(ordinary, _plan=layout)
                        scratch = guarded_empty(compiled.workspace_bytes + 4, 'u1')
                        stats.array[...] = rng.normal(0, .2, stats.array.shape).astype('f4')
                        with ordinary.prepare(*args) as baseline, compiled.prepare(*args, workspace=scratch.array[4:]) as candidate:
                            for replay in range(3):
                                if replay == 2:
                                    stats.array.flat[:8] = [np.nan, np.inf, -np.inf, 0., -0., 1e-38, -1e-38, 1.]
                                    weights[0].array.reshape(-1).view('u2')[:6] = [0x7fc1,0x7f80,0xff80,0,0x8000,1]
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
                            self.assertEqual(bundle.manifest['shared_grid']['version'], 6 if enabled else 5)
                            with bundle.load(pool=pool) as loaded:
                                out.array.fill(np.nan); loaded(*args)
                                np.testing.assert_array_equal(expected.view('u4'), out.array.view('u4'))
                        if enabled:
                            manifest = Path(path) / 'function.json'
                            original = manifest.read_text()
                            data = json.loads(original)
                            data['shared_grid']['version'] = 5
                            try:
                                manifest.write_text(json.dumps(data))
                                with self.assertRaises(ValueError):
                                    FunctionBundle(path)
                            finally:
                                manifest.write_text(original)
                        for guard in (x, *weights, stats, out, scratch):
                            guard.check()


if __name__ == '__main__':
    unittest.main()
