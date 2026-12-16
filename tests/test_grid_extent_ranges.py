"""Static extents and bounded trip counts retain conservative grid addresses."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, arange, input_tensor, jit, kernel, load, load_function, program_id, store
from aks.grid_affine import GridAffineAnalysis
from aks.grid_context import grid_scope
from aks.grid_memory import _Budget, prove_grid_shape, reference_footprints
from aks.source_memory import buffer_input


def extent_copy(source: Buffer, destination: Buffer, count, mode=0, shift=0):
    row = program_id(0)
    width = source.extent(1)
    if mode == 3:
        row = row // 2
    if mode == 0 or mode == 3:
        blocks = source.T.extent(0) // 4
    elif mode == 1:
        blocks = row + 1
    else:
        blocks = count & 15
    for step in range(blocks):
        index = row * width + step * 4 + arange(4) + shift
        value = load(source, index, mask=index < source.shape[0] * source.shape[1])
        store(destination, index, value + 1, mask=index < destination.shape[0] * destination.shape[1])


def trace(mode=0, shift=0):
    with grid_scope((4,)):
        return kernel(extent_copy).trace(buffer_input('source', (4, 64), 'i32'),
            buffer_input('destination', (4, 64), 'i32'), input_tensor('count', (), 'i32'),
            mode=mode, shift=shift)


class GridExtentRangeTests(unittest.TestCase):
    def test_symbolic_ownership_and_precise_head_stride(self):
        for mode in range(3):
            graph = trace(mode)
            with patch('aks.grid_memory._prove', side_effect=AssertionError('enumerated fallback')):
                self.assertEqual(prove_grid_shape(graph, (4,)), 'symbolic')
            analysis = GridAffineAnalysis((4,))
            reference_footprints(graph, {'_aks_grid_id_0': analysis.coordinate(0)},
                                 _Budget(100000), analysis=analysis)
            for accesses in analysis.accesses.values():
                for _, value in accesses:
                    self.assertEqual(value.coefficients, (64,))
                    self.assertGreaterEqual(value.residual.low, 0)
                    self.assertLess(value.residual.high, 64)

    def test_intervals_enclose_exact_per_program_accesses(self):
        # Concrete grid coordinates make the varying trip count exact; the
        # compact whole-grid envelope must cover every resulting address.
        for mode in (0, 1):
            graph = trace(mode)
            analysis = GridAffineAnalysis((4,))
            reference_footprints(graph, {'_aks_grid_id_0': analysis.coordinate(0)},
                                 _Budget(100000), analysis=analysis)
            for row in range(4):
                exact = reference_footprints(graph, {'_aks_grid_id_0': np.array(row, 'i4')},
                                             _Budget(100000), compact=False)
                for name, modes in exact.items():
                    for write, offsets in enumerate(modes):
                        if not offsets:
                            continue
                        self.assertIsNotNone(offsets)
                        envelopes = [(value.coefficients[0]*row + value.residual.low,
                                      value.coefficients[0]*row + value.residual.high)
                                     for flag, value in analysis.accesses[name] if flag == bool(write)]
                        for lo, hi in offsets.intervals:
                            for address in range(lo, hi+1):
                                self.assertTrue(any(a <= address <= b for a, b in envelopes))

    def test_overlapping_rows_still_rejected(self):
        with self.assertRaises(ValueError):
            prove_grid_shape(trace(3), (4,))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeGridExtentRangeTests(unittest.TestCase):
    def test_replay_bounded_counts_and_compiler_free_export(self):
        from aks.runtime import Compiler
        rng = np.random.default_rng(251100)
        for backend in ('llvm', 'c'):
            with tempfile.TemporaryDirectory() as directory:
                compiler = Compiler(cache_dir=Path(directory)/'cache')
                source = rng.integers(-20, 20, (4, 64), dtype='i4')
                output = np.full_like(source, -123)
                count = np.array(0, 'i4')
                with jit(extent_copy, compiler=compiler, backend=backend) as entry:
                    for mode in range(3):
                        with entry[4].prepare(source, output, count, mode=mode) as call:
                            for trips in (-2147483648, -1, 0, 1, 7, 15, 2147483647):
                                count[...] = trips
                                source[...] = rng.integers(-20, 20, source.shape)
                                output.fill(-123)
                                call()
                                expected = np.full_like(source, -123)
                                for row in range(4):
                                    blocks = 16 if mode == 0 else row+1 if mode == 1 else trips & 15
                                    expected[row, :4*blocks] = source[row, :4*blocks] + 1
                                np.testing.assert_array_equal(output, expected)
                            path = call.export(Path(directory)/f'export-{mode}')
                        with patch.object(Compiler, 'build', side_effect=AssertionError('AOT recompiled')):
                            with load_function(path) as loaded:
                                output.fill(-123)
                                loaded(source, output, count, mode=mode)
                                np.testing.assert_array_equal(output, expected)
