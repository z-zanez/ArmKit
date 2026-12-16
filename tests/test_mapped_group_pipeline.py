"""An ordered column sum and BF16 projection may share a pipelined map."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, bfloat16_dtype, jit, load_block, store_block
from aks import mapped_group_pipeline
from aks.runtime import Compiler


def centered_projection(x: Buffer, w: Buffer, out: Buffer):
    block = load_block(x, (0, 0), x.shape)
    rhs = load_block(w, (0, 0), w.shape)
    values = (block - block.max(0, keepdims=True)).exp(approximation='nonpositive-table')
    sums = values.sum(0, keepdims=True, order='ordered')
    store_block(out, (0, 0), values.cast('bf16').T @ rhs + sums.T)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled LX2')
class MappedGroupPipelineTests(unittest.TestCase):
    def test_ordered_projection_and_shift_fallback(self):
        rng = np.random.default_rng(345682)
        with tempfile.TemporaryDirectory() as tmp:
            for backend in ('llvm', 'c'):
                for rows in (64, 80):
                    with self.subTest(backend=backend, rows=rows):
                        x = rng.normal(0, .5, (rows, 32)).astype('f4')
                        w = rng.normal(size=(rows, 64)).astype(bfloat16_dtype())
                        out = np.empty((32, 64), 'f4')
                        outputs = []
                        for active in (False, True):
                            seen = []
                            real = mapped_group_pipeline.lower
                            def lower(driver, versioned):
                                result = real(driver, versioned) if active else versioned
                                if active and len(result.body) > len(versioned.body):
                                    seen.append(True)
                                return result
                            cache = Path(tmp) / backend / str(rows) / str(active)
                            with jit(centered_projection, backend=backend, compiler=Compiler(cache_dir=cache)) as fn:
                                with patch.object(mapped_group_pipeline, 'lower', lower):
                                    exe = fn.compile(x, w, out)
                                if active:
                                    self.assertTrue(seen)
                                with exe.prepare(x, w, out) as run:
                                    base = x.copy()
                                    for offset in (0., 256.):
                                        x[:] = base + offset
                                        out.fill(np.nan)
                                        run()
                                        self.assertTrue(np.isfinite(out).all())
                                        outputs.append(out.copy().view('u4'))
                                    x[:] = base
                        np.testing.assert_array_equal(outputs[:2], outputs[2:])
