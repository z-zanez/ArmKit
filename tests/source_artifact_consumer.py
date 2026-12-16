"""Fresh source-function consumer: no source import, tracing or compiler."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from aks import load_function
from aks.frontend import KernelDefinition
from aks.runtime import Compiler, Toolchain

directory, mode = Path(sys.argv[1]), sys.argv[2]
with patch.object(Toolchain, 'discover', side_effect=AssertionError('compiler discovery')), \
     patch.object(Compiler, '_build_artifact', side_effect=AssertionError('compiler invocation')), \
     patch.object(KernelDefinition, 'trace_result', side_effect=AssertionError('traced original source')):
    with load_function(directory) as loaded:
        if mode == 'structured':
            x = np.arange(57, dtype='f4').reshape(3, 19)[:, ::-1]
            y = np.ones_like(x) * 3
            args = ((x, y), np.zeros(2, 'i4'))
        elif mode == 'parallel':
            x = np.arange(665, dtype='f4').reshape(35, 19)[:, ::-1]
            args = (x,)
        elif mode == 'mutable':
            x = np.zeros(3, 'f4')
            allowed = np.array(True)
            args = x, allowed
        else:
            x = np.arange(35, dtype='f4').reshape(7, 5)[:, ::-1] / 50
            a = np.arange(55, dtype='f4').reshape(5, 11)[:, ::-1] / 80
            b = np.arange(33, dtype='f4').reshape(11, 3)[:, ::-1] / 50
            bias = np.arange(11, dtype='f4') / 10
            args = x, a, b, bias
        call = loaded.prepare(*args)
        for step in range(3):
            result = call()
            if mode == 'structured':
                np.testing.assert_array_equal(result[0], (y - x) * 2)
                np.testing.assert_array_equal(result[1][0], x + 1)
                np.testing.assert_array_equal(result[1][1], result[0])
            elif mode == 'parallel':
                np.testing.assert_array_equal(result, x * 2 + 1)
            elif mode == 'mutable':
                np.testing.assert_array_equal(result, 1 + step * 3)
                np.testing.assert_array_equal(x, [3 * (step + 1), 0, 0])
            else:
                expected = np.maximum((x.astype('f8') + 1) @ a.astype('f8') + bias, 0) @ b.astype('f8')
                np.testing.assert_allclose(result[0], expected, rtol=3e-5, atol=3e-5)
                assert result[0] is result[1][0]
            if mode != 'mutable': x *= -.5
        if mode == 'mutable':
            allowed[...] = False
            try:
                call()
            except RuntimeError as error:
                assert 'rejected after first update' in str(error)
            else:
                raise AssertionError('runtime assertion ignored')
            assert x[0] == 10
            allowed[...] = True
            assert call() == 11
        call.close()
    try:
        loaded(*args)
    except RuntimeError:
        pass
    else:
        raise AssertionError('closed function accepted a call')
print('SOURCE_ARTIFACT_COMPILER_FREE_PASS', mode)
