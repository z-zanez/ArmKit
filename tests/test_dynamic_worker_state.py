import ctypes
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Buffer, Target, jit, load, program_id


def affine_recurrence(offsets: Buffer, gains: Buffer, sources: Buffer):
    row = program_id(0)
    begin = load(offsets, row)
    end = load(offsets, row + 1)
    state = (begin - begin).cast('f32')
    for i in range(begin, end):
        state = state * load(gains, i) + load(sources, i)
    return state


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires native toolchain')
class DynamicWorkerState(unittest.TestCase):
    def test_ordered_fp32_recurrence_and_first_fault(self):
        offsets = np.array([0, 0, 1, 4, 7], dtype='i4')
        gains = np.array([1, -2, 3, -1, 2, -1, 4], dtype='f4')
        sources = np.arange(1, 8, dtype='f4')
        arrays = dict(offsets=offsets, gains=gains, sources=sources)
        expected = []
        for begin, end in zip(offsets, offsets[1:]):
            state = 0.
            for i in range(begin, end):
                state = state * gains[i] + sources[i]
            expected.append(state)
        p = ctypes.c_void_p
        for backend in ('c', 'llvm'):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as temp:
                with jit(affine_recurrence, backend=backend, target=Target.host()) as op:
                    package = op[4].export_worker(Path(temp) / 'worker', offsets, gains, sources)
                spec = json.loads((package/'worker.json').read_text())
                self.assertEqual(spec['workspace_bytes_per_worker'], 0)
                fn = ctypes.CDLL(str(package/spec['library'])).armkit_run_range
                fn.argtypes = [ctypes.POINTER(p), ctypes.POINTER(p), ctypes.POINTER(ctypes.c_int64),
                               p, ctypes.c_uint64, ctypes.c_uint64]
                fn.restype = ctypes.c_int
                inputs = (p*3)(*(arrays[v['argument']].ctypes.data for v in spec['inputs']))
                out = np.full(4, -999., dtype='f4')
                outputs = (p*1)(out.ctypes.data)
                strides = (ctypes.c_int64*4)(1, 1, 1, 1)
                self.assertEqual(fn(inputs, outputs, strides, None, 0, 4), 0)
                np.testing.assert_array_equal(out, expected)
                try:
                    offsets[-1] += 1
                    out.fill(-999.)
                    self.assertNotEqual(fn(inputs, outputs, strides, None, 0, 4), 0)
                    np.testing.assert_array_equal(out, [*expected[:-1], -999.])
                finally:
                    offsets[-1] -= 1
