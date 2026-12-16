"""End a real source row at an inaccessible page to check SME halo loads."""
import ctypes
import mmap
import os
from pathlib import Path
import unittest

import numpy as np

from aks import Schedule, jit, static_range
from aks.pool import NativePool
from aks.runtime import Compiler


def box25(field, weights):
    rows, cols = field.shape[0] - 4, field.shape[1] - 4
    result = field[:rows, :cols] * weights[0]
    for x in static_range(5):
        subtotal = weights[5*x] * field[:rows, x:x+cols]
        for y in static_range(1, 5):
            subtotal = subtotal + weights[5*x+y] * field[y:y+rows, x:x+cols]
        if x == 0:
            result = subtotal
        else:
            result = result + subtotal
    return result


def guarded_field(rows, cols, padding):
    pitch = cols + padding
    size = ((rows - 1) * pitch + cols) * 8
    page = mmap.PAGESIZE
    end = ((size + page - 1) // page) * page
    mapping = mmap.mmap(-1, end + page)
    address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.mprotect(ctypes.c_void_p(address + end), ctypes.c_size_t(page), 0):
        raise OSError(ctypes.get_errno(), 'mprotect')
    return np.ndarray((rows, cols), dtype=np.float64, buffer=mapping,
                      offset=end - size, strides=(pitch * 8, 8))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires an allocated LX2')
class StreamingNeighborhoodTests(unittest.TestCase):
    def test_last_tile_ends_at_protected_page(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'streaming-box')
        cpu = min(os.sched_getaffinity(0))
        rng = np.random.default_rng(510)
        schedule = Schedule(matrix_engine='sme', tile=(8, 64, 1), math_mode='fast')
        with NativePool(1, cpus=(cpu,), compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                with jit(box25, schedule=schedule, pool=pool, compiler=compiler,
                         backend=backend) as kernel:
                    for padding in (0, 3):
                        field = guarded_field(20, 4228, padding)
                        field[:] = rng.normal(size=field.shape)
                        weights = rng.normal(size=25)
                        reference = sum(weights[x*5+y] * field[y:y+16, x:x+4224]
                                        for x in range(5) for y in range(5))
                        np.testing.assert_allclose(kernel(field, weights), reference,
                                                   rtol=3e-13, atol=3e-13)
