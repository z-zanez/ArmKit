"""Compiler-free parallel replay with independent numerical references."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from aks import OperatorBundle
from aks.runtime import Compiler, Toolchain

directory, mode = Path(sys.argv[1]), sys.argv[2]
with patch.object(Toolchain, 'discover', side_effect=AssertionError('compiler discovery')), \
     patch.object(Compiler, '_build_artifact', side_effect=AssertionError('compiler invocation')):
    bundle = OperatorBundle(directory)
    with bundle.create_pool() as pool:
        assert pool.compiler is None
        executable = bundle.load(pool=pool)
        if mode in ('shared', 'empty'):
            m = 0 if mode == 'empty' else 33
            a = (np.arange(m * 19, dtype='f4').reshape(m, 19) / 500)[:, ::-1]
            b = (np.arange(19 * 35, dtype='f4').reshape(19, 35) / 500)[:, ::-1]
            values = dict(a=a, b=b)
            reference = lambda: a.astype('f8') @ b.astype('f8')
            shape = m, 35
            dtype = 'f4'
        else:
            dtype = 'f8' if mode == 'scalar' else 'f4'
            x = np.arange(35 * 19, dtype=dtype).reshape(35, 19)[:, ::-1]
            values = dict(x=x)
            reference = lambda: x * 2 + 1
            shape = 35, 19
        backing = np.full((shape[0], shape[1] * 2), -71, dtype=dtype)
        output = backing[:, ::-2]
        raw = np.full(executable.workspace_bytes + 128, 0xA5, dtype='u1')
        workspace = raw[64:-64]
        call = executable.prepare_launch(**values, outputs=(output,), workspace=workspace)
        for _ in range(3):
            next(iter(values.values()))[...] *= -.5
            call()
            np.testing.assert_allclose(output, reference(), rtol=3e-5, atol=3e-5)
            np.testing.assert_array_equal(backing[:, ::2], -71)
            np.testing.assert_array_equal(raw[:64], 0xA5)
            np.testing.assert_array_equal(raw[-64:], 0xA5)
    try:
        call()
    except RuntimeError:
        pass
    else:
        raise AssertionError('closed pool replay was accepted')
print('PARALLEL_ARTIFACT_COMPILER_FREE_PASS', mode)
