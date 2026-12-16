"""Early exports must preserve ordering, state lifetime and stored bundles."""
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from aks import CpuTopology, FunctionBundle, Schedule, jit
from aks.block_policy import DEFAULT_POLICY
from aks import mapped_matrix_epilogue as fusion
from examples.source_block_attention import attention


class MappedEpiloguePolicyTests(unittest.TestCase):
    def test_unrelated_driver_and_private_invocation_keep_original_path(self):
        self.assertIsNone(fusion.lower(object(), object()))
        self.assertIsNone(fusion.lower(SimpleNamespace(mapped_epilogues_enabled=True,
                                                       domain_axes=()), object()))

    def test_frontier_is_scoped_even_when_lowering_fails(self):
        original = object()
        driver = SimpleNamespace(mapped_epilogue_frontier=original, materialized={})
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with fusion.frontier(driver, (), 0, (), excluded=(), destinations=()):
                self.assertIsNot(driver.mapped_epilogue_frontier, original)
                raise RuntimeError('intentional')
        self.assertIs(driver.mapped_epilogue_frontier, original)

    def test_unfinished_reduction_and_future_slots_cannot_be_captures(self):
        from aks.ir import input_tensor
        from aks import region_epilogue
        x, w = input_tensor('x', (32, 16), 'f32'), input_tensor('w', (32, 64), 'f32')
        probability = x.exp()
        total = probability.sum(0, keepdims=True)
        product = probability.T @ w
        state = input_tensor('state', (16, 64), 'f32')
        output = product + state
        groups = ((total,), (product,), (output,))
        driver = SimpleNamespace(mapped_epilogues_enabled=True, domain_axes=(1,),
            streamed_fp32_current=(product, probability, total), row_epilogue=None,
            materialized={state: (0, 'f32')}, filling_materialized=set(), region_values={})
        with fusion.frontier(driver, groups, 0, (output,), excluded=(), destinations=()):
            future = input_tensor('future', (16, 64), 'f32')
            driver.materialized[future] = (4096, 'f32')
            for leaf, ready in ((total, False), (probability, False), (future, False), (state, True)):
                plan = SimpleNamespace(leaves={'capture': leaf}, selected={product, output})
                with patch.object(region_epilogue, 'plan_epilogue', return_value=plan), \
                     patch.object(region_epilogue, 'terminal_state_destinations', return_value={}) as proof:
                    self.assertIsNone(fusion.lower(driver, product))
                    self.assertEqual(proof.called, ready)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm required')
class MappedEpilogueNativeTests(unittest.TestCase):
    def test_shared_state_fresh_inputs_tails_and_bundle_replay(self):
        from aks.grid_shared_packing import lower
        from aks.grid_shared_launch import compile_shared_grid
        from aks.runtime import Compiler
        from aks.pool import NativePool
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'mapped-exports'
        compiler = Compiler(cache_dir=root/'cache')
        rng = np.random.default_rng(110331)
        schedule = Schedule(matrix_engine='sme', _block_policy=DEFAULT_POLICY, _block_automatic=True)
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='single-numa'), compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                for length, causal in ((64, False), (65, False), (64, True)):
                    with self.subTest(backend=backend, length=length, causal=causal):
                        guards = [guarded_copy(rng.normal(0, .2, (8, length, 64)).astype('f4')) for _ in range(3)]
                        output = guarded_empty((8, length, 64), 'f4')
                        arrays = [g.array for g in guards] + [output.array]
                        kwargs = dict(query_rows=32, key_rows=32, causal=causal, probability_dtype='f32')
                        with jit(attention, compiler=compiler, pool=pool, backend=backend, schedule=schedule) as fn:
                            ordinary = replace(fn[((length+31)//32, 8)].compile(*arrays, **kwargs), _shared=None)
                            plans = [lower(ordinary.kernel, ordinary.core.schedule, pool.target, ordinary.grid,
                                           domain_workers=2, _mapped_epilogues=active) for active in (False, True)]
                            if causal:
                                # Runtime-dependent key extents cannot share the
                                # owner-local preparation used by this fusion.
                                self.assertEqual(plans, [None, None])
                                control = candidate = ordinary
                            else:
                                self.assertTrue(all(p is not None for p in plans))
                                from aks.vector_phases import walk
                                selected = any(i.attrs.get('mapped_epilogue') for i in walk(plans[1].computation.body))
                                # Strict exp on a masked remainder keeps a separate update.
                                self.assertEqual(selected, length % kwargs['key_rows'] == 0)
                                control, candidate = [compile_shared_grid(ordinary, _plan=p) for p in plans]
                            with control.prepare(*arrays, **kwargs) as old, candidate.prepare(*arrays, **kwargs) as call:
                                for replay in range(3):
                                    if replay == 2:
                                        guards[0].array.flat[:4] = [np.nan, np.inf, -np.inf, -100.]
                                    old(); expected = output.array.copy(); output.array.fill(np.nan); call()
                                    np.testing.assert_allclose(output.array, expected, rtol=0, atol=0, equal_nan=True)
                                    finite = np.isfinite(expected)
                                    np.testing.assert_array_equal(output.array[finite].view('u4'), expected[finite].view('u4'))
                                    if replay < 2:
                                        q, k, v = [g.array.astype('f8') for g in guards]
                                        scores = (q @ k.transpose(0, 2, 1)) * .125
                                        if causal:
                                            scores[:, np.triu_indices(length, 1)[0], np.triu_indices(length, 1)[1]] = -1e30
                                        probabilities = np.exp(scores-scores.max(-1, keepdims=True))
                                        ref = (probabilities/probabilities.sum(-1, keepdims=True)) @ v
                                        np.testing.assert_allclose(output.array, ref, rtol=3e-5, atol=3e-5)
                                    for guard in (*guards, output): guard.check()
                                    if replay < 2: guards[0].array[...] *= -.5
                            if length == 64 and not causal:
                                for index, compiled in enumerate((control, candidate)):
                                    path = compiled.export(root/f'{backend}-{index}')
                                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('replay compiled')):
                                        bundle = FunctionBundle(path)
                                        shared = bundle.manifest['shared_grid']
                                        self.assertEqual(shared.get('export_version', shared['version']),
                                                         10 if index else 9)
                                        with bundle.load(pool=pool) as entry:
                                            output.array.fill(np.nan); entry(*arrays, **kwargs)
                                            np.testing.assert_allclose(output.array, expected, rtol=0, atol=0, equal_nan=True)


if __name__ == '__main__': unittest.main()
