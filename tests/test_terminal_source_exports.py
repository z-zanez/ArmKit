"""Compiler-free source-function loading across terminal-view plan versions."""
from contextlib import nullcontext
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import jit, load_function
from aks.partition import _Rewrite


def transpose_view(x):
    return x.transpose(1, 0)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires LX2 allocation')
class TerminalSourceExportTests(unittest.TestCase):
    def test_old_and_new_parallel_function_exports(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        original_init = _Rewrite.__init__
        def legacy_init(self, **kwargs):
            original_init(self, preserve_terminal_views=False)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compiler = Compiler(cache_dir=root/'cache')
            values = np.arange(513*1021, dtype='f4').reshape(513, 1021)
            with NativePool(4, compiler=compiler) as pool:
                for backend in ('c', 'llvm'):
                    for old in (False, True):
                        with patch.object(_Rewrite, '__init__', legacy_init) if old else nullcontext():
                            with jit(transpose_view, compiler=compiler, backend=backend, pool=pool) as function:
                                compiled = function.compile(values)
                                self.assertEqual(compiled.schedule.threads, 4)
                                destination = compiled.export(root/f'{backend}-{old}')
                        with patch.object(Compiler, '__init__', side_effect=AssertionError('reload compiled')):
                            with load_function(destination, pool=pool) as loaded:
                                for inputs in (values, values[::-1, ::-1]):
                                    np.testing.assert_array_equal(loaded(inputs).view('u4'), inputs.T.view('u4'))


if __name__ == '__main__':
    unittest.main()
