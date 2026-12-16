"""Matrix snapshot aliases keep their original values across visible writes."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from aks import Buffer, input_tensor, jit, load_block, store_block
from aks.assertions import after
from aks.lowering import Lowerer


def snapshots(a: Buffer, b: Buffer, output: Buffer, count):
    for i in range(count):
        left = load_block(a, (0, 0, 0), (1, 33, 63)).reshape(33, 63)
        right = load_block(b, (0, 0, 0), (1, 63, 35)).reshape(63, 35)
        store_block(a, (0, 0, 0), 0, block_shape=a.shape)
        store_block(b, (0, 0, 0), 0, block_shape=b.shape)
        store_block(output, (0, 0), left @ right + left.sum(1, keepdims=True))


class FlatViewTests(unittest.TestCase):
    def test_only_bit_preserving_flat_views_and_completed_effects(self):
        origin = input_tensor('a', (2, 3))
        pending = input_tensor('pending', (), 'i32')
        driver = SimpleNamespace(materialized={origin: (64, 'f32')}, region_values={})
        driver.completed_capture_effect = lambda n: Lowerer.completed_capture_effect(driver, n)
        view = origin.reshape(3, 2)
        self.assertTrue(Lowerer.reuse_capture(driver, view, view))
        self.assertEqual(driver.materialized[view], (64, 'f32'))
        for view in (origin.T, origin.cast('bf16'), after(pending, origin)):
            self.assertFalse(Lowerer.reuse_capture(driver, view, view))
        driver.region_values[pending] = object()
        view = after(pending, origin).reshape(6)
        self.assertTrue(Lowerer.reuse_capture(driver, view, view))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 required')
class NativeFlatViewTests(unittest.TestCase):
    def test_saved_views_survive_public_mutation_and_replay(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'flat-views')
        rng = np.random.default_rng(812)
        for backend in ('c', 'llvm'):
            aa, bb = rng.normal(0, .2, (1,33,63)).astype('f4'), rng.normal(0, .2, (1,63,35)).astype('f4')
            a, b = guarded_copy(aa), guarded_copy(bb)
            output = guarded_empty((33,35), 'f4')
            count = np.array(1, 'i4')
            with jit(snapshots, compiler=compiler, backend=backend) as entry:
                compiled = entry.compile(a.array, b.array, output.array, count)
                workspace = guarded_empty((compiled.workspace_bytes,), 'u1')
                with compiled.prepare(a.array,b.array,output.array,count,workspace=workspace.array) as call:
                    for trips in (-1,0,1,2):
                        for sign in (1,-1):
                            a.array[...] = aa * sign
                            b.array[...] = bb
                            output.array.fill(-17)
                            count[...] = trips
                            call()
                            if trips < 1:
                                wanted = np.full((33,35), -17)
                            elif trips == 1:
                                left = (aa*sign).astype('f8')[0]
                                wanted = left @ bb.astype('f8')[0] + left.sum(1,keepdims=True)
                            else:
                                wanted = np.zeros((33,35))
                            np.testing.assert_allclose(output.array, wanted, rtol=3e-5, atol=3e-6)
                            for guard in (a,b,output,workspace):
                                guard.check()


if __name__ == '__main__':
    unittest.main()
