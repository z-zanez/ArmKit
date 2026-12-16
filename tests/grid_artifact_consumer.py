"""Source-free, compiler-free grid replay against independent NumPy results."""
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from aks import load_function
from aks.frontend import KernelDefinition
from aks.pool import NativePool
from aks.runtime import Compiler, Toolchain


directory, mode = Path(sys.argv[1]), sys.argv[2]
if mode in ('tiled', 'empty'):
    arrays = (np.arange(19, dtype='i4'), np.full(19, -3, 'i4'))
elif mode == 'structured':
    arrays = (np.arange(5, dtype='i4'),)
elif mode in ('composition', 'empty-composition', 'updated'):
    arrays = (np.arange(6, dtype='f4').reshape(2, 3), np.arange(12, dtype='f4').reshape(3, 4) / 8)
    if mode == 'updated': arrays += (np.arange(4, dtype='f4'),)
elif mode == 'atomic':
    arrays = (np.zeros(2, dtype='i4'), np.asarray(3, dtype='i4'))
elif mode == 'conflict':
    arrays = (np.zeros(4, dtype='i4'),)
else:
    raise ValueError(mode)

with ExitStack() as guards:
    guards.enter_context(patch.object(Compiler, '__init__', side_effect=AssertionError('compiler')))
    guards.enter_context(patch.object(Toolchain, 'discover', side_effect=AssertionError('toolchain')))
    guards.enter_context(patch.object(KernelDefinition, 'trace_result', side_effect=AssertionError('source trace')))
    if mode.startswith('empty'):
        guards.enter_context(patch.object(NativePool, '_from_library', side_effect=AssertionError('empty pool')))
    with load_function(directory, **({'max_internal_bytes': 0} if mode.startswith('empty') else {})) as loaded:
        if mode == 'conflict':
            try:
                loaded.prepare(*arrays)
            except ValueError as error:
                assert any(word in str(error) for word in ('overlap', 'conflict', 'ownership'))
            else:
                raise AssertionError('unproved cross-program writes were accepted')
            np.testing.assert_array_equal(arrays[0], 0)
        else:
            with loaded.prepare(*arrays) as call:
                for step in range(3):
                    result = call()
                    if mode == 'tiled':
                        np.testing.assert_array_equal(arrays[1], arrays[0] * 2)
                        np.testing.assert_array_equal(result, [arrays[0][:8].sum(), arrays[0][8:16].sum(), arrays[0][16:].sum()])
                    elif mode == 'empty':
                        assert result.shape == (0,)
                        np.testing.assert_array_equal(arrays[1], -3)
                    elif mode == 'structured':
                        expected = arrays[0][None, None, :] + np.arange(2)[:, None, None] + np.arange(3)[None, :, None]
                        np.testing.assert_array_equal(result[0], expected)
                        np.testing.assert_array_equal(result[1][0], np.arange(6).reshape(2, 3))
                    elif mode == 'composition':
                        expected = np.broadcast_to((arrays[0] @ arrays[1])[None, None] + np.arange(2)[:, None, None, None], (2, 3, 2, 4))
                        np.testing.assert_allclose(result[0], expected, rtol=3e-5, atol=3e-5)
                        assert result[0] is result[1][0]
                    elif mode == 'empty-composition':
                        assert result[0].shape == (0, 3, 2, 4)
                        assert result[0] is result[1][0]
                    elif mode == 'updated':
                        np.testing.assert_array_equal(arrays[2], np.arange(4) + step + 1)
                        np.testing.assert_allclose(result[0], (arrays[0] @ arrays[1])[None] * arrays[2][:, None, None], rtol=3e-5, atol=3e-5)
                        np.testing.assert_array_equal(result[1][0], arrays[2])
                        # Ordered effects may give repeated expressions distinct output roots.
                        np.testing.assert_array_equal(result[0], result[1][1])
                    elif mode == 'atomic':
                        np.testing.assert_array_equal(arrays[0], np.array([9, 6]) * (step + 1))
                    if mode != 'atomic': arrays[0][...] += 1
    try:
        loaded(*arrays)
    except RuntimeError as error:
        assert 'closed' in str(error)
    else:
        raise AssertionError('closed function accepted execution')
print('GRID_ARTIFACT_COMPILER_FREE_PASS ' + mode)
