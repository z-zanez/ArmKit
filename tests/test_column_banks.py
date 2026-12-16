"""Banked column exports preserve matrix order, extrema and saved bundles."""
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from aks import Buffer, CpuTopology, FunctionBundle, Schedule, jit, load_block, program_id, store_block
from aks.block_policy import DEFAULT_POLICY
from aks import column_banks
from aks.region_sme import RegionSMELowerer


SME_AUTO = Schedule(matrix_engine='sme', _block_policy=DEFAULT_POLICY, _block_automatic=True)


def centered(x: Buffer, w: Buffer, out: Buffer):
    state = load_block(x, (0, 0), x.shape)
    weight = load_block(w, (0, 0), w.shape)
    for step in range(2):
        value = (state @ weight) * .125
        value = value - value.max(0, keepdims=True)
        state = value @ weight.T
    store_block(out, (0, 0), state)


def recurrence(x: Buffer, weights: Buffer, back: Buffer, out: Buffer, steps):
    head, start = program_id(1), program_id(0) * 32
    state = load_block(x, (head, start, 0), (1, 32, 64)).reshape(32, 64)
    for step in range(steps):
        w = load_block(weights, (head, step, 0, 0), (1, 1, 64, 32)).reshape(64, 32)
        z = load_block(back, (head, step, 0, 0), (1, 1, 32, 64)).reshape(32, 64)
        scores = (state @ w) * .125
        state = ((scores - scores.max(0, keepdims=True)) @ z) * .125
    store_block(out, (head, start, 0), state.reshape(1, 32, 64))


class ColumnBankPolicyTests(unittest.TestCase):
    def test_wide_bfloat_columns_require_complete_packed_banks(self):
        product = SimpleNamespace(shape=(256, 128), args=(SimpleNamespace(
            shape=(256, 64), dtype=SimpleNamespace(value='bf16')),))
        plan = SimpleNamespace(product=product, child=SimpleNamespace(schedule=Schedule(), lanes=16))
        driver = SimpleNamespace(banked_columns_enabled=True, bf16_column_banks_enabled=True,
                                 automatic_blocks=True, wide_bfloat_columns=True,
                                 target=SimpleNamespace(sme_bits=512, sve_bits=512))
        for product.shape, expected in [((256, 128), True), ((256, 256), True),
                                        ((128, 256), False), ((256, 129), False)]:
            self.assertEqual(column_banks.eligible(driver, plan), expected)
        product.shape = (256, 128)
        driver.wide_bfloat_columns = False
        self.assertFalse(column_banks.eligible(driver, plan))

    def test_selection_requires_automatic_complete_fp32_panels(self):
        from aks import Schedule
        product = SimpleNamespace(shape=(224, 32), args=(SimpleNamespace(
            shape=(224, 64), dtype=SimpleNamespace(value='f32')),))
        plan = SimpleNamespace(product=product, child=SimpleNamespace(schedule=Schedule()))
        driver = SimpleNamespace(banked_columns_enabled=True, automatic_blocks=True,
                                 target=SimpleNamespace(sve_bits=512, sme_bits=512))
        self.assertTrue(column_banks.eligible(driver, plan))
        for attribute in ('banked_columns_enabled', 'automatic_blocks'):
            setattr(driver, attribute, False)
            self.assertFalse(column_banks.eligible(driver, plan))
            setattr(driver, attribute, True)
        for shape in ((31, 32), (224, 33), (16, 32)):
            product.shape = shape
            self.assertFalse(column_banks.eligible(driver, plan))
        product.shape = (224, 32)
        driver.target.sve_bits = 256
        self.assertFalse(column_banks.eligible(driver, plan))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution')
class ColumnBankNativeTests(unittest.TestCase):
    def test_wide_bfloat_bundle_replays_new_and_previous_layouts(self):
        from aks import bfloat16_dtype
        from aks.grid_shared_packing import lower
        from aks.grid_shared_launch import compile_shared_grid
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from examples.source_block_attention import attention

        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'wide-bfloat'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(5414)
        inputs = tuple(rng.normal(0, .3, (8, 512, 64)).astype(bfloat16_dtype()) for _ in range(3))
        output = np.empty(inputs[0].shape, 'f4')
        options = dict(query_rows=128, key_rows=256, causal=False,
                       probability_dtype='bf16', exp_approximation='nonpositive-table')
        cpus = CpuTopology.host().select(2, policy='single-numa')
        with NativePool(2, cpus=cpus, compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                with jit(attention, compiler=compiler, pool=pool, backend=backend) as fn:
                    raw = replace(fn[(4, 8)].compile(*inputs, output, **options), _shared=None)
                    for wide in (False, True):
                        plan = lower(raw.kernel, raw.core.schedule, pool.target, raw.grid,
                                     domain_workers=2, _wide_bfloat_columns=wide)
                        self.assertIsNotNone(plan)
                        compiled = compile_shared_grid(raw, _plan=plan)
                        with compiled.prepare(*inputs, output, **options) as call:
                            call()
                        if not wide:
                            previous = output.copy()
                        else:
                            np.testing.assert_array_equal(output.view('u4'), previous.view('u4'))
                        bundle = FunctionBundle(compiled.export(root / f'{backend}-{wide}'))
                        self.assertEqual(bundle.manifest['shared_grid']['version'] == 26, wide)
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('recompiled')):
                            with bundle.load(pool=pool) as loaded:
                                output.fill(np.nan)
                                loaded(*inputs, output, **options)
                                np.testing.assert_array_equal(output.view('u4'), previous.view('u4'))

    def test_fresh_inputs_special_values_and_incomplete_panels(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'column-banks-cache')
        rng = np.random.default_rng(110230)
        for backend in ('c', 'llvm'):
            for m, k, n in ((32,64,32), (48,64,32), (224,64,32),
                            (31,64,32), (48,63,32), (48,64,33)):
                with self.subTest(backend=backend, shape=(m,k,n)):
                    x = guarded_copy(rng.normal(0,.2,(m,k)).astype('f4'))
                    w = guarded_copy(rng.normal(0,.2,(k,n)).astype('f4'))
                    out = guarded_empty((m,k),'f4')
                    chosen = []
                    original = column_banks.configure
                    def configure(*args):
                        chosen.append(True)
                        return original(*args)
                    with jit(centered,compiler=compiler,backend=backend,schedule=SME_AUTO) as control_entry, \
                         jit(centered,compiler=compiler,backend=backend,schedule=SME_AUTO) as candidate_entry:
                        with patch.object(RegionSMELowerer,'banked_columns_enabled',False):
                            control = control_entry.compile(x.array,w.array,out.array)
                        with patch.object(column_banks,'configure',configure):
                            candidate = candidate_entry.compile(x.array,w.array,out.array)
                        self.assertEqual(bool(chosen),m%16==0 and k==64 and n==32)
                        workspace = guarded_empty(candidate.workspace_bytes+4,'u1')
                        with control.prepare(x.array,w.array,out.array) as old, \
                             candidate.prepare(x.array,w.array,out.array,workspace=workspace.array[4:]) as call:
                            for iteration in range(3):
                                if iteration==2: x.array.flat[:4]=[np.nan,np.inf,-np.inf,-0.]
                                old(); expected=out.array.copy(); out.array.fill(np.nan); call()
                                np.testing.assert_allclose(out.array,expected,rtol=0,atol=0,equal_nan=True)
                                finite=np.isfinite(expected)
                                np.testing.assert_array_equal(out.array[finite].view('u4'),expected[finite].view('u4'))
                                if iteration<2:
                                    ref=x.array.astype('f8')
                                    for step in range(2):
                                        score=(ref@w.array.astype('f8'))*.125
                                        ref=(score-score.max(0,keepdims=True))@w.array.astype('f8').T
                                    np.testing.assert_allclose(out.array,ref,rtol=3e-5,atol=3e-6)
                                x.array[...] *= -.25; w.array[...] *= -.5
                            for guard in (x,w,out,workspace): guard.check()

    def test_new_and_legacy_shared_bundle_without_compiler(self):
        from aks.grid_shared_packing import lower
        from aks.grid_shared_launch import compile_shared_grid
        from aks.pool import NativePool
        from aks.runtime import Compiler
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'column-bank-bundles'
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(110231)
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='single-numa'),compiler=compiler) as pool:
            for backend in ('c','llvm'):
                x=rng.normal(0,.2,(8,64,64)).astype('f4')
                w=rng.normal(0,.2,(8,2,64,32)).astype('f4')
                z=rng.normal(0,.2,(8,2,32,64)).astype('f4')
                out=np.empty_like(x)
                with jit(recurrence,compiler=compiler,pool=pool,backend=backend,schedule=SME_AUTO) as fn:
                    raw=replace(fn[(2,8)].compile(x,w,z,out,2),_shared=None)
                    expected=x.astype('f8').copy()
                    for step in range(2):
                        for head in range(8):
                            for row in (0,32):
                                score=expected[head,row:row+32]@w[head,step].astype('f8')*.125
                                expected[head,row:row+32]=(score-score.max(0))@z[head,step].astype('f8')*.125
                    for enabled in (False,True):
                        plan=lower(raw.kernel,raw.core.schedule,pool.target,raw.grid,
                                   domain_workers=2,_column_banks=enabled)
                        self.assertIsNotNone(plan)
                        compiled=compile_shared_grid(raw,_plan=plan)
                        with compiled.prepare(x,w,z,out,2) as call:call()
                        np.testing.assert_allclose(out,expected,rtol=3e-5,atol=3e-6)
                        actual=out.copy()
                        path=compiled.export(root/f'{backend}-{enabled}')
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('replay compiled')):
                            bundle=FunctionBundle(path)
                            layout = bundle.manifest['shared_grid']
                            self.assertEqual(layout.get('export_version', layout['version']) == 9, enabled)
                            with bundle.load(pool=pool) as entry:
                                out.fill(np.nan); entry(x,w,z,out,2)
                                np.testing.assert_array_equal(out.view('u4'),actual.view('u4'))


if __name__=='__main__':unittest.main()
