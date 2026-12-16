import os
import unittest

import numpy as np

from aks import Kernel, Schedule, arange, input_tensor, select
from aks.sve_fp64_pointwise import FP64PointwiseLowerer
from aks.vector_phases import walk
from test_auto_schedule import TARGET


def graph(n, *, drop=False, wrong_carry=False, reverse=False):
    x, y = [input_tensor(key, (8*n,), 'u8') for key in ('x','y')]
    digits, carry = [], None
    for j in range(8):
        terms = [x[i::8].cast('f64') * y[j-i::8].cast('f64') for i in range(j+1)]
        if drop and j==4:
            terms.pop()
        total = sum(terms[1:], terms[0]).sum(0)
        if carry is not None:
            total = carry + total
        carry = (total / (128. if wrong_carry and j==3 else 256.)).floor()
        digits.append((total - carry * 256.).cast('u8', rounding='trunc', saturate=True))
    if reverse:
        digits.reverse()
    result = digits[0]
    for i in range(1,8):
        result = select(arange(8).eq(i), digits[i], result)
    return Kernel('columns', result)


class RadixTests(unittest.TestCase):
    def test_proof(self):
        for options in ({}, {'drop':True}, {'wrong_carry':True}, {'reverse':True}):
            g = graph(49, **options)
            s = Schedule(matrix_engine='sve', tile=(1, TARGET.sve_bits // 64, 1))
            p = FP64PointwiseLowerer(g,s,TARGET).lower()
            self.assertEqual(any(i.op=='arm_f64_word_mla' for i in walk(p.body)), not options)

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','requires LX2')
    def test_overflow_tail_and_noncontiguous(self):
        from aks.runtime import Compiler
        from aks.target import Target
        cc = Compiler()
        rng = np.random.default_rng(501)
        for n in (5, 113):
            g = graph(n)
            for backend in ('c', 'llvm'):
                s = Schedule(matrix_engine='sve', tile=(1, Target.host().sve_bits // 64, 1))
                p = FP64PointwiseLowerer(g,s,Target.host()).lower()
                self.assertTrue(any(i.op == 'arm_f64_word_mla' for i in walk(p.body)))
                exe = cc.build(g,backend=backend,schedule=s).native(cc)
                a,b = [rng.integers(0,256,size=8*n+1,dtype='u1')[1:] for _ in range(2)]
                for x,y in ((a,b), (a[::-1],b), (a,np.broadcast_to(b[:1],b.shape)),
                            (np.full_like(a,255),np.full_like(b,255))):
                    buf = np.full(10,17,dtype='u1')
                    exe.prepare(x=x,y=y,outputs=(buf[1:9],))()
                    total = sum(int(a)*int(b) for a,b in zip(x.copy().view('<u8'), y.copy().view('<u8')))
                    self.assertEqual(buf[1:9].tobytes(), (total%(1<<64)).to_bytes(8,'little'))
                    np.testing.assert_array_equal(buf[[0,9]],17)
