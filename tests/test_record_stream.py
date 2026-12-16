import unittest

import numpy as np

from aks import arange, kernel, load, store
from aks.atomic_memory import _walk, ATOMIC_BOUNDS_STATUS
from aks.source_memory import buffer_input
from test_atomic_memory import NATIVE, host_function
from test_source_memory import invoke_program
from test_sve_reference import program


@kernel
def signed(raw):
    j = arange(37)
    lo = load(raw, j*2, mask=j<33).cast('i32')
    hi = load(raw, j*2+1, mask=j<33).cast('i32')
    return (lo + ((hi ^ 128)-128)*256).sum(0)


@kernel
def unsigned(raw):
    j = arange(37)-3
    live = (j>=0) & (j<33)
    lo = load(raw, j*2, mask=live).cast('i32')
    hi = load(raw, j*2+1, mask=live).cast('i32')
    return (lo + hi*256).sum(0)


@kernel
def different(raw):
    j = arange(37)
    lo = load(raw, j*2, mask=j<33).cast('i32')
    hi = load(raw, j*2+1, mask=j<32).cast('i32')
    return (lo + hi*256).sum(0)


@kernel
def rows(raw):
    i = arange(5).reshape(5,1)*9 + arange(37).reshape(1,37)
    lo = load(raw, i*2, mask=i<53).cast('i32')
    hi = load(raw, i*2+1, mask=i<53).cast('i32')
    return ((lo + hi*256)*3).sum(1)


@kernel
def changed(raw):
    j = arange(37)
    lo = load(raw, j*2, mask=j<33).cast('i32')
    store(raw, 1, 0)
    hi = load(raw, j*2+1, mask=j<33).cast('i32')
    return (lo + hi*256).sum(0)


def build(f, n=66):
    return program(f.trace(buffer_input('raw', (n,), 'u8')))


class RecordTests(unittest.TestCase):
    @unittest.skipUnless(NATIVE, 'requires LX2')
    def test_complete_and_boundary_rows(self):
        p = build(rows,106)
        reads = [i for i in _walk(p.body) if i.attrs.get('byte_halfword')]
        self.assertEqual({i.attrs.get('in_bounds', False) for i in reads},{True,False})
        for backend in ('c','llvm'):
            raw = np.random.default_rng(2).integers(0,256,107,dtype='u1')[1:]
            with host_function(p, backend) as fn:
                fn.workspace_owner = np.empty((p.workspace_bytes+7)//8,'f8')
                status, (out,) = invoke_program(fn,p.kernel,dict(raw=raw))
                self.assertEqual(status,0)
                np.testing.assert_array_equal(out, p.kernel.interpret(raw=raw)[0])

    def test_guards(self):
        for f, fast in ((signed,True),(unsigned,True),(different,False),(changed,False)):
            p = build(f)
            self.assertEqual(any(i.attrs.get('byte_halfword') for i in _walk(p.body)), fast, f)

    @unittest.skipUnless(NATIVE, 'requires LX2')
    def test_tail_holes_unaligned_and_partial_record(self):
        for f in (signed, unsigned, different, changed):
            for n in (65,66):
                p = build(f,n)
                for backend in ('c','llvm'):
                    raw = np.random.default_rng(77).integers(0,256,n+1,dtype='u1')[1:]
                    before = raw.copy()
                    with host_function(p, backend) as fn:
                        fn.workspace_owner = np.empty((p.workspace_bytes+7)//8,'f8')
                        status, (out,) = invoke_program(fn, p.kernel, dict(raw=raw))
                    if n==65 and f is not different:
                        self.assertEqual(status,ATOMIC_BOUNDS_STATUS)
                    else:
                        self.assertEqual(status,0)
                        expected, = p.kernel.interpret(raw=before)
                        np.testing.assert_array_equal(out,expected)
                        np.testing.assert_array_equal(raw,before)
