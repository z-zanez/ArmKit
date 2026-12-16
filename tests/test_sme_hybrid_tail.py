"""Hybrid tail rows are read directly and must not add ZA packing panels."""
import os
from pathlib import Path
import unittest

import numpy as np
from aks import Schedule, jit
from aks.arm import lower_sme
from aks.runtime import Compiler
from tests.test_fp32_grid import make_kernel, target
from tests.test_scan import instructions


def matmul(a, b):
    return a @ b


class TailPackingTests(unittest.TestCase):
    def test_only_za_rows_are_transposed(self):
        for rows in range(1, 5):
            for tail in range(1, 5):
                m = 16 * rows + tail
                for hybrid in (False, True):
                    schedule = Schedule(matrix_engine='sme', _hybrid_fp32=hybrid,
                                        za_pack=True, streaming_packing=True)
                    program = lower_sme(make_kernel((m,32,17)), schedule, target())
                    streams = [ins for ins in instructions(program.setup) if ins.op == 'arm_stream']
                    self.assertTrue(streams)
                    self.assertEqual(streams[0].body[0].attrs['extent'], rows if hybrid else rows+1)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution')
class NativeTailPackingTests(unittest.TestCase):
    def test_tail_rows_and_views(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'tail-cache')
        rng = np.random.default_rng(932)
        for backend in ('c', 'llvm'):
            for m, n, k in ((20,17,15),(36,35,17),(52,64,31),(68,65,33),
                            (17,1,1),(19,128,63),(49,31,16),(65,7,32)):
                a = rng.uniform(-1,1,(m,k)).astype('f4')
                b = rng.uniform(-1,1,(k,n)).astype('f4')
                with jit(matmul, compiler=compiler, backend=backend) as fn:
                    for aa, bb in ((a,b),(a[::-1],b),(a.T.copy().T,b.T.copy().T)):
                        expected = aa.astype('f8') @ bb.astype('f8')
                        np.testing.assert_allclose(fn(aa,bb), expected, rtol=2e-4, atol=2e-5)


if __name__ == '__main__':
    unittest.main()
