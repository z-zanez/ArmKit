import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aks import BlockPolicy, ExecutionResources, Target, jit
from aks.cache_locality import row_panel_depth
from aks.function_bundle import FunctionBundle
from aks.runtime import Compiler
from aks.schedule import Schedule


def product(a, b):
    return a @ b


class RowPanelTests(unittest.TestCase):
    def test_live_panel_budget_and_edge_work(self):
        for lanes in (4, 8, 16):
            tile = (2 * lanes, 2 * lanes, 32)
            cache = 128 * lanes ** 2
            shape = (128 * lanes + 1, 32 * lanes + 1, 20 * lanes + 3)
            depth = row_panel_depth(tile, shape, lanes, cache)
            self.assertGreater(depth, 0)
            self.assertEqual(depth % lanes, 0)
            self.assertLessEqual(4 * depth * 4 * lanes, cache // 2)
            for budget in (0, None, 128 * cache):
                self.assertEqual(row_panel_depth(tile, shape, lanes, budget), 0)
            self.assertEqual(row_panel_depth(tile, (shape[0], lanes, shape[2]), lanes, cache), 0)
        self.assertNotIn('_fp32_panel_depth', Schedule().to_dict())

    def test_ragged_packing_and_single_final_inspection(self):
        from types import SimpleNamespace
        from aks.auto_schedule import _default_serial_preparation
        from aks.cache_locality import fp32_preparation
        from aks import Kernel, input_tensor
        from test_auto_schedule import TARGET, offline_compiler

        seed = (16, 16, 32)
        basic, preferred, depth = fp32_preparation(seed, (1409,1537,641), 16, 768<<10,
                                                   serial_grid=True, allow_panels=True)
        self.assertIsNotNone(basic)
        self.assertEqual(depth, 0)
        for budget in (None, 0):
            self.assertEqual(fp32_preparation(seed, (1409,1537,641), 16, budget,
                serial_grid=True, allow_panels=True), (None,None,0))
        kernel = Kernel('product', input_tensor('a',(4096,4096)) @ input_tensor('b',(4096,4096)))
        cc = offline_compiler()
        options = dict(compiler=cc, target=TARGET, backend='llvm', serial_grid=True,
                       cache_bytes=768<<10, allow_host_queries=False)
        with patch.object(cc, 'inspect', return_value=SimpleNamespace(workspace_bytes=128)) as inspect:
            selected = _default_serial_preparation(kernel, Schedule(matrix_engine='sme'), **options)
        self.assertGreater(selected._fp32_panel_depth, 0)
        self.assertEqual(inspect.call_count, 1)
        with patch.object(cc, 'inspect', side_effect=[ValueError('unavailable'),SimpleNamespace(workspace_bytes=128)]):
            fallback = _default_serial_preparation(kernel, Schedule(matrix_engine='sme'), **options)
        self.assertEqual(fallback._fp32_panel_depth, 0)
        self.assertTrue(fallback.pack_rhs)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled SME test')
class NativeRowPanelTests(unittest.TestCase):
    def test_strides_tails_rebinding_and_bundle(self):
        rng = np.random.default_rng(9287)
        target = Target.host()
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])
        cc = Compiler(cache_dir=root/'cache')
        resources = ExecutionResources(target, 1, 32 << 10)
        for backend in ('c','llvm'):
            for m,n,k in ((256,320,192),(1025,337,191)):
                a = rng.uniform(-1,1,(m,k)).astype('f4')
                b = rng.uniform(-1,1,(k,n)).astype('f4')
                options = dict(compiler=cc, resources=resources, backend=backend)
                with jit(product, **options) as old_fn, jit(product, policy=BlockPolicy(), **options) as fn:
                    with patch('aks.cache_locality.row_panel_depth',return_value=0):
                        old = old_fn.compile(a,b)
                    new = fn.compile(a,b)
                    self.assertGreater(new.schedule._fp32_panel_depth,0)
                    self.assertLess(new.workspace_bytes,old.workspace_bytes)
                    path = new.export(root/f'{backend}-{m}')
                    out = np.full(m*n+32,4321,'f4')
                    work = np.full(new.workspace_bytes+128,175,'u1')
                    with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('bundle compiled')), FunctionBundle(path).load() as deployed:
                        for aa,bb in ((a,b),(a[::-1,::-1],b[::-1]),(a.T.copy().T,b.T.copy().T)):
                            for executable in (new,deployed):
                                with executable.prepare(aa,bb,outputs=out[16:-16].reshape(m,n),workspace=work[64:-64]) as run:
                                    for _ in range(2):
                                        aa[:,0] *= -1
                                        out[16:-16].fill(np.nan)
                                        run()
                                        ref = old(aa,bb)
                                        np.testing.assert_array_equal(out[16:-16].view('u4'),ref.ravel().view('u4'))
                                        np.testing.assert_array_equal(out[:16],4321)
                                        np.testing.assert_array_equal(out[-16:],4321)
                                        np.testing.assert_array_equal(work[:64],175)
                                        np.testing.assert_array_equal(work[-64:],175)
