"""Host execution of the scalar backend; not Arm performance evidence."""

import importlib.util
import unittest

import numpy as np

from aks import input_tensor
from test_integer_language import integer_program, reference
from test_ordering_llvm import execute_host


@unittest.skipUnless(importlib.util.find_spec('llvmlite'), 'optional LLVM runtime missing')
class IntegerLLVMTests(unittest.TestCase):
    def test_exhaustive_bytes_and_random_int32(self):
        from llvmlite import binding as llvm
        llvm.initialize_native_target()
        llvm.initialize_native_asmprinter()
        rng = np.random.default_rng(3186)
        for dtype, kind in (('i1', 'i8'), ('u1', 'u8'), ('i4', 'i32')):
            info = np.iinfo(dtype)
            if kind == 'i32':
                a = rng.integers(info.min, info.max + 1, size=(64, 35), dtype=dtype)
                b = rng.integers(info.min, info.max + 1, size=(64, 35), dtype=dtype)
                b[:, :8] = np.array([0, -1, 1, -3, 3, -32, 31, 32], dtype)
                a[:8] = info.min
            else:
                a = np.arange(info.min, info.max + 1, dtype=dtype)[:, None]
                b = a.T
            graph = integer_program.trace(input_tensor('a', a.shape, kind), input_tensor('b', b.shape, kind))
            expected = reference(a, b)
            actual = execute_host(llvm, graph, dict(a=a, b=b), expected)
            for result, wanted in zip(actual, expected): np.testing.assert_array_equal(result, wanted)


if __name__ == '__main__': unittest.main()
