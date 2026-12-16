import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from aks import Buffer, Schedule, bfloat16_dtype, jit, load_block, store_block
from aks import consumer_bfloat_stream as stream
from aks.runtime import Compiler
from aks.testing import guarded_copy, guarded_empty


def projected_sum(x: Buffer, w: Buffer, out: Buffer, sums: Buffer):
    rhs = load_block(w, (0, 0), w.shape)
    weights = load_block(x, (0, 0), x.shape).exp(approximation='nonpositive-table')
    total = weights.sum(0, keepdims=True, order='ordered')
    product = weights.cast('bf16').T @ rhs
    store_block(out, (0, 0), product + total.T)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm required')
class BankedResultTests(unittest.TestCase):
    def test_three_banks_and_column_tail(self):
        rng = np.random.default_rng(39)
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']))
        schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard', tile=(16,64,32))
        for backend in ('c','llvm'):
            for n in (192, 193):
                with self.subTest(backend=backend, n=n):
                    x = guarded_copy(-rng.uniform(0,5,(48,32)).astype('f4'))
                    w = guarded_copy(rng.normal(size=(48,n)).astype(bfloat16_dtype()))
                    out, sums = guarded_empty((32,n),'f4'), guarded_empty((1,32),'f4')
                    args = (x.array, w.array, out.array, sums.array)
                    with jit(projected_sum,compiler=compiler,backend=backend,schedule=schedule) as ref_fn:
                        with patch.object(stream,'lower',return_value=None):
                            ref_fn(*args)
                        expected = out.array.copy()
                    out.array.fill(np.nan)
                    with jit(projected_sum,compiler=compiler,backend=backend,schedule=schedule) as fn:
                        selected = []
                        original = stream.lower
                        def record(*args, **kwargs):
                            value = original(*args, **kwargs)
                            if value is not None:
                                selected.append(True)
                            return value
                        with patch.object(stream,'lower', record):
                            candidate = fn.compile(*args)
                        self.assertEqual(bool(selected), n == 192)
                        ws = guarded_empty(candidate.workspace_bytes,'u1')
                        with candidate.prepare(*args,workspace=ws.array) as run:
                            run()
                        np.testing.assert_array_equal(out.array.view('u4'),expected.view('u4'))
                        for allocation in (x,w,out,sums,ws):
                            allocation.check()
