"""Clamp-aware address certificates retain tail ownership without enumeration."""
import itertools
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from aks import Buffer, Kernel, input_tensor, jit, kernel, load_block, program_id, select, store_block
from aks.grid_affine import AffineBounds, GridAffineAnalysis
from aks.grid_context import grid_scope
from aks.grid_intervals import Bounds, evaluate, selected_extremum
from aks.grid_memory import prove_grid_shape
from aks.source_memory import buffer_input


def panel_copy(source: Buffer, output: Buffer, macro=320, panel=32, conflict=False):
    first = program_id(0)*macro
    if conflict:
        first = (program_id(0)//2)*macro
    remaining = source.extent(1)-first
    rows = select(remaining < macro, remaining, macro)
    count = (rows+panel-1)//panel
    for part in range(count):
        start = first+part*panel
        value = load_block(source, (program_id(1), start, 0), (1, panel, 4))
        store_block(output, (program_id(1), start, 0), value+1)


class ClampedRangeTests(unittest.TestCase):
    def test_minmax_encloses_integer_oracle(self):
        for dtype in ('i8', 'u8', 'i32'):
            a, b = input_tensor('a', (), dtype), input_tensor('b', (), dtype)
            for condition in (a < b, a <= b, a > b, a >= b):
                for yes, no in ((a, b), (b, a)):
                    expression = select(condition, yes, no)
                    graph = Kernel('minmax_bounds', expression)
                    self.assertIsNotNone(selected_extremum(expression))
                    limits = np.iinfo(np.dtype(dtype.replace('i32', 'int32').replace('i8', 'int8').replace('u8', 'uint8')))
                    values = sorted(set((int(limits.min), 0, 1, int(limits.max))))
                    for lo, hi in itertools.combinations_with_replacement(values, 2):
                        env = {a: Bounds(lo, hi), b: Bounds(0, 1)}
                        for node in graph.nodes:
                            if node not in env: env[node] = evaluate(node, [env[n] for n in node.args])
                        bound = env[expression]
                        for x, y in itertools.product((lo, hi), (0, 1)):
                            actual = int(graph.interpret(a=np.array(x, dtype=limits.dtype),
                                                         b=np.array(y, dtype=limits.dtype))[0])
                            self.assertLessEqual(bound.low, actual)
                            self.assertGreaterEqual(bound.high, actual)

    def test_affine_minmax_preserves_common_grid_stride(self):
        a, b = input_tensor('a', (), 'i32'), input_tensor('b', (), 'i32')
        analysis = GridAffineAnalysis((4,))
        left = analysis.add(analysis.linear(analysis.coordinate(0), 32), Bounds(0, 20))
        right = analysis.add(analysis.linear(analysis.coordinate(0), 32), Bounds(10, 30))
        for condition, expected in ((a < b, Bounds(0, 20)), (a > b, Bounds(10, 30))):
            result = analysis.evaluate(select(condition, a, b), [Bounds(0, 1), left, right])
            self.assertIsInstance(result, AffineBounds)
            self.assertEqual(result.coefficients, (32,))
            self.assertEqual(result.residual, expected)

    def test_unrelated_select_is_not_a_clamp(self):
        a, b = input_tensor('a', (), 'i32'), input_tensor('b', (), 'i32')
        self.assertIsNone(selected_extremum(select(a < b, a, b+1)))
        self.assertIsNone(selected_extremum(select(a < 4, a, 5)))

    def test_tail_panels_use_symbolic_proof_and_conflicts_stay_rejected(self):
        for length, macro, panel in ((513,320,32), (1280,320,64), (1280,384,128), (7,16,4)):
            grid = ((length+macro-1)//macro, 768)
            with grid_scope(grid):
                graph = kernel(panel_copy).trace(
                    buffer_input('source', (768,length,4), 'i32'),
                    buffer_input('output', (768,length,4), 'i32'), macro=macro, panel=panel)
            with patch('aks.grid_memory._prove', side_effect=AssertionError('enumerated fallback')):
                self.assertEqual(prove_grid_shape(graph, grid), 'symbolic')
        with grid_scope((2,1)):
            graph = kernel(panel_copy).trace(buffer_input('source',(1,640,4),'i32'),
                buffer_input('output',(1,640,4),'i32'), conflict=True)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            prove_grid_shape(graph, (2,1))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeClampedRangeTests(unittest.TestCase):
    def test_partial_panels_replay_and_guards(self):
        from aks.runtime import Compiler
        for backend in ('c', 'llvm'):
            with tempfile.TemporaryDirectory() as directory:
                compiler = Compiler(cache_dir=Path(directory)/'cache')
                for length in (7, 16, 37):
                    source = np.arange(3*length*4, dtype='i4').reshape(3,length,4)
                    guarded = np.full(source.size+32, -717, dtype='i4')
                    output = guarded[16:-16].reshape(source.shape)
                    with jit(panel_copy, compiler=compiler, backend=backend) as entry:
                        with entry[((length+15)//16, 3)].prepare(source, output, macro=16, panel=4) as call:
                            for _ in range(2):
                                source += 7
                                output.fill(-717)
                                call()
                                np.testing.assert_array_equal(output, source+1)
                                self.assertTrue(np.all(guarded[:16] == -717))
                                self.assertTrue(np.all(guarded[-16:] == -717))
