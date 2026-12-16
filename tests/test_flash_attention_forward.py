"""Validate the two visible ranges of an upper-left causal FlashAttention grid."""
import os
import unittest
from pathlib import Path

import numpy as np

from aks import CpuTopology, bfloat16_dtype, jit
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.testing import guarded_copy, guarded_empty
from aks import Buffer, arange, constant_table, load_block, program_id, store_block
from examples.source_block_attention import attention, _update_key_block


def uniform_masked_tiles(q: Buffer, k: Buffer, v: Buffer, out: Buffer):
    # All workers visit the same shared key panels with distinct per-row masks.
    h, first = program_id(1), program_id(0) * 32
    query = load_block(q, (h, first, 0), (1, 32, 64)).reshape(32, 64)
    maximum = constant_table((-3.4028234663852886e38,)).broadcast_to((32, 1))
    total = constant_table((0.0,)).broadcast_to((32, 1))
    value_sum = constant_table((0.0,)).broadcast_to((32, 64))
    rows = first + arange(32).reshape(32, 1)
    for block in range((k.extent(1) + 47) // 48):
        start = block * 48
        keys = load_block(k, (h, start, 0), (1, 48, 64)).reshape(48, 64)
        values = load_block(v, (h, start, 0), (1, 48, 64)).reshape(48, 64)
        cols = start + arange(48).reshape(1, 48)
        valid = (cols < k.extent(1)) & (cols <= rows)
        maximum, total, value_sum = _update_key_block(query, keys, values, maximum, total,
            value_sum, valid, True, True, 'f32', 'nonpositive-linear')
    store_block(out, (h, first, 0), (value_sum / total).reshape(1, 32, 64))



@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'allocated SME CPU required')
class FlashAttentionForwardTests(unittest.TestCase):
    def test_prefix_diagonal_tail_and_replay(self):
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'flash-forward'
        compiler = Compiler(cache_dir=root / 'cache')
        cpus = CpuTopology.host().select(2, policy='single-numa')
        rng = np.random.default_rng(193)
        with NativePool(2, cpus=cpus, compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                for precision in ('f32', 'bf16'):
                    dtype = 'f4' if precision == 'f32' else bfloat16_dtype()
                    for nq, nk, causal, width in ((79, 61, True, 23), (35, 93, True, 23),
                                                  (35, 93, False, 23), (97, 131, True, 64)):
                        with self.subTest(backend=backend, precision=precision, nq=nq, nk=nk, causal=causal):
                            def array(length, width):
                                return guarded_copy(rng.normal(0, 1, (2, length, width)).astype(dtype))

                            q, k, v = array(nq, 32), array(nk, 32), array(nk, width)
                            out = guarded_empty((2, nq, width), 'f4')
                            args = tuple(buf.array for buf in (q, k, v, out))
                            mode = None if nq == 35 else ('nonpositive-table' if precision == 'bf16'
                                                         else 'nonpositive-linear')
                            with jit(attention, compiler=compiler, pool=pool, backend=backend) as func:
                                entry = func[((nq + 15) // 16, 2)]
                                with entry.prepare(*args, query_rows=16, key_rows=16, causal=causal,
                                                   probability_dtype=precision, exp_approximation=mode) as run:
                                    for repeat in range(2):
                                        if repeat:
                                            k.array[:, 17:] *= 3
                                            v.array[:, 17:] += 8
                                        out.array.fill(np.nan)
                                        run()
                                        scores = q.array.astype('f8') @ k.array.astype('f8').transpose(0, 2, 1)
                                        scores *= 32 ** -.5
                                        if causal:
                                            scores = np.where(np.arange(nk) <= np.arange(nq)[:, None], scores, -np.inf)
                                        weights = np.exp(scores - scores.max(2, keepdims=True))
                                        expected = (weights / weights.sum(2, keepdims=True)) @ v.array.astype('f8')
                                        tol = .018 if precision == 'bf16' else .00006
                                        np.testing.assert_allclose(out.array, expected, atol=tol, rtol=tol)
                                        if causal and repeat:
                                            np.testing.assert_array_equal(before, out.array[:, :17])
                                        before = out.array[:, :17].copy()
                                        for buf in (q, k, v, out):
                                            buf.check()

    def test_masked_shared_bundles_replay_both_layout_revisions(self):
        from dataclasses import replace
        from unittest.mock import patch
        from aks import FunctionBundle, Schedule
        from aks.block_policy import BlockPolicy
        from aks.grid_shared_launch import compile_shared_grid
        from aks.grid_shared_packing import lower
        from aks.resources import compilation_resources
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'mask-replay'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(1847)
        inputs = [rng.normal(0, .3, (4, 137, 64)).astype('f4') for _ in range(3)]
        out = np.empty_like(inputs[0])
        args = (*inputs, out)
        kwargs = {}
        schedule = Schedule(matrix_engine='sme', _block_policy=BlockPolicy(), _block_automatic=True)
        cpus = CpuTopology.host().select(2, policy='single-numa')
        with NativePool(2, cpus=cpus, compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                with jit(uniform_masked_tiles, compiler=compiler, pool=pool, backend=backend, schedule=schedule) as fn:
                    raw = replace(fn[(5, 4)].compile(*args, **kwargs), _shared=None)
                    for current in (False, True):
                        with compilation_resources(fn.resources):
                            plan = lower(raw.kernel, raw.core.schedule, pool.target, raw.grid,
                                         domain_workers=2, _elementwise_map_masks=current)
                        self.assertIsNotNone(plan)
                        compiled = compile_shared_grid(raw, _plan=plan)
                        with compiled.prepare(*args, **kwargs) as run:
                            out.fill(np.nan)
                            run()
                            expected = out.copy()
                        self.assertTrue(np.isfinite(expected).all())
                        path = compiled.export(root / f'{backend}-{current}')
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('recompiled')):
                            bundle = FunctionBundle(path)
                            shared = bundle.manifest['shared_grid']
                            self.assertEqual(shared.get('transpose_version', shared['version']) == 24, current)
                            with bundle.load(pool=pool) as run:
                                out.fill(np.nan)
                                run(*args, **kwargs)
                            np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
