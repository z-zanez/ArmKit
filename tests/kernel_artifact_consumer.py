"""Fresh-process consumer for a trusted, relocated unloaded-kernel export."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from aks import load_bundle
from aks.runtime import Compiler, Toolchain

directory, mode = Path(sys.argv[1]), sys.argv[2]
with patch.object(Toolchain, 'discover', side_effect=AssertionError('compiler discovery')), \
     patch.object(Compiler, '_build_artifact', side_effect=AssertionError('compiler invocation')):
    executable = load_bundle(directory)
    if mode == 'sme':
        x = np.arange(85, dtype='f4').reshape(17, 5) / 100
        y = np.arange(165, dtype='f4').reshape(5, 33) / 100
        actual = executable(x=x, y=y)[0]
        np.testing.assert_allclose(actual, x.astype('f8') @ y.astype('f8') + 1, rtol=3e-5, atol=3e-5)
    elif mode == 'mutable':
        values = np.zeros(3, 'f4')
        np.testing.assert_array_equal(executable(buffer=values, allowed=np.array(True))[0], 1)
        np.testing.assert_array_equal(values, [3, 0, 0])
    else:
        values = np.arange(57, dtype='f8' if mode == 'scalar' else 'f4').reshape(3, 19)[:, ::-1]
        np.testing.assert_array_equal(executable(x=values)[0], values * 2 + 1)
print('KERNEL_ARTIFACT_COMPILER_FREE_PASS', mode)
