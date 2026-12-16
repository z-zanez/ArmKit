"""Native coverage for dense output prefetch and strict spatial tiling."""
import os
from pathlib import Path
from dataclasses import replace
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.auto_schedule import _default_schedule
from aks.runtime import Compiler
from aks.target import Target


def neighborhood(field, coefficients, height, width, offsets):
    result = None
    for i, (dy, dx) in enumerate(offsets):
        term = coefficients[i] * field[dy:dy + height, dx:dx + width]
        result = term if result is None else result + term
    return result


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires an allocated LX2')
class NeighborhoodLocalityTests(unittest.TestCase):
    def test_source_and_destination_pitch(self):
        cache = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'neighborhood-locality'
        compiler = Compiler(cache_dir=cache)
        target = Target.host()
        rng = np.random.default_rng(421)
        cross = [(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)]
        dense = [(y, x) for x in range(5) for y in range(5)]
        for fast, h, w, offsets in [(True, 128, 256, dense), (False, 29, 77, cross),
                                     (False, 33, 1031, dense)]:
            field_shape = h + max(y for y, x in offsets), w + max(x for y, x in offsets)
            a = input_tensor('a', field_shape, 'f64')
            c = input_tensor('c', (len(offsets),), 'f64')
            graph = Kernel('spatial_filter', neighborhood(a, c, h, w, offsets))
            values = rng.normal(size=field_shape)
            weights = rng.normal(size=len(offsets))
            for backend in ('llvm', 'c'):
                schedule = (Schedule(matrix_engine='sme', tile=(8, 64, 1), math_mode='fast')
                            if fast else _default_schedule(graph, compiler=compiler, target=target,
                                                           backend=backend))
                exe = compiler.build(graph, backend=backend, target=target,
                                     schedule=replace(schedule, output_layout='strided'))
                if fast:
                    directory = Path(exe.library).parent
                    if backend == 'llvm':
                        source = (directory/'kernel.ll').read_text()
                        self.assertRegex(source, r'llvm\.prefetch[^\n]*i32 1, i32 3, i32 1')
                    else:
                        source = (directory/'kernel.c').read_text()
                        self.assertIn('__builtin_prefetch((const double*)arg_output_', source)
                for reverse in (False, True):
                    src = values[:, ::-1] if reverse else values
                    stride = 2 if reverse else 1
                    storage = np.full((h + 2, w * stride + 3), 1981.)
                    dst = storage[1:h+1, 1:1+w*stride:stride]
                    exe.prepare(a=src,c=weights,outputs=(dst,))()
                    ref = neighborhood(src, weights, h, w, offsets)
                    if fast:
                        np.testing.assert_allclose(dst,ref,rtol=2e-13,atol=2e-13)
                    else:
                        np.testing.assert_array_equal(dst.view('u8'),ref.view('u8'))
                    guard = np.ones(storage.shape, dtype=bool)
                    guard[1:h+1, 1:1+w*stride:stride] = False
                    self.assertTrue(np.all(storage[guard] == 1981.))
