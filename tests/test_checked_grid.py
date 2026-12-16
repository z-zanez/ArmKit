import unittest
from unittest.mock import patch
import numpy as np
from aks import Buffer, arange, jit, load, program_id, store
from aks.pool import NativePool


def update(source: Buffer,dst: Buffer):
    idx=program_id(0)*4+arange(4)
    store(dst,idx,load(source,idx)*2)


class CheckedGridTests(unittest.TestCase):
    def exercise(self,backend,native):
        x=np.arange(32,dtype='f4')
        out=np.zeros_like(x)
        with NativePool(4) as pool, jit(update,backend=backend,pool=pool) as fn:
            with patch('aks.runtime.native_checks_available',return_value=native):
                with fn[8].prepare(x,out) as replay:
                    self.assertEqual(replay.native_call.batch.buffer_checks,'native' if native else 'python')
                    replay()
                    np.testing.assert_array_equal(out,2*x)
                    out.flags.writeable=False
                    with self.assertRaises(ValueError): replay()
                    out.flags.writeable=True
                    x.shape=(4,8)
                    with self.assertRaises(ValueError): replay()
                    x.shape=(32,)
                    x+=3
                    replay()
                    np.testing.assert_array_equal(out,2*x)

    def test_native_c(self): self.exercise('c',True)
    def test_native_llvm(self): self.exercise('llvm',True)
    def test_python_fallback(self): self.exercise('c',False)

    def test_ordinary_rebinds_new_outputs(self):
        with NativePool(4) as pool, jit(update,backend='c',pool=pool) as fn:
            a=np.arange(32,dtype='f4')
            x,y=np.zeros_like(a),np.zeros_like(a)
            fn[8](a,x)
            fn[8](a+3,y)
            np.testing.assert_array_equal(x,2*a)
            np.testing.assert_array_equal(y,2*(a+3))
