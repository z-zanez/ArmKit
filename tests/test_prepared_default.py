import os,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from aks import jit
from aks.runtime import Compiler
from aks.function_bundle import FunctionBundle

def mm(a,b):return a@b

class DefaultPreparedTests(unittest.TestCase):
    def test_retained_and_ordinary_paths(self):
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'default-cache')
        for backend in ('c','llvm'):
            with jit(mm,compiler=compiler,backend=backend) as fn:
                a=np.ones((19,32),dtype='f4');b=np.ones((32,32),dtype='f4')
                compiled=fn.compile(a,b)
                for prepare in (fn.prepare,compiled.prepare):
                    with prepare(a,b) as call:
                        self.assertIsNotNone(call.native_call._native_dispatch)
                        np.testing.assert_array_equal(call(),32.)
                        a*=2;np.testing.assert_array_equal(call(),64.);a/=2
                        a.flags.writeable=False
                        with self.assertRaises(ValueError):call()
                        a.flags.writeable=True
                        np.testing.assert_array_equal(call(),32.)
                    with self.assertRaises(RuntimeError):call()
                # A dense JIT call creates one private replay binding. Later
                # arrays reuse it. Calling the compiled object is one-shot.
                first = fn(a,b)
                np.testing.assert_array_equal(first,32.)
                with patch('aks.runtime._automatic_native_prepared',side_effect=AssertionError('repeated native setup')):
                    np.testing.assert_array_equal(fn(a*2,b),64.)
                    np.testing.assert_array_equal(first,32.)
                    np.testing.assert_array_equal(compiled(a,b),32.)
                with patch('platform.python_implementation',return_value='PyPy'):
                    with compiled.prepare(a,b) as call:
                        self.assertIsNone(call.native_call._native_dispatch)
                path=compiled.export(Path(os.environ['AKS_TEST_ARTIFACTS'])/f'{backend}-export')
                with FunctionBundle(path).load() as loaded:
                    with loaded.prepare(a,b) as call:
                        np.testing.assert_array_equal(call(),32.)

if __name__=='__main__':unittest.main(verbosity=2)
