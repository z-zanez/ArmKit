import os
import unittest

import numpy as np

from aks import Kernel, input_tensor
from aks.compiler_pipeline import plan_source
from aks.layout_traversal import streamed_byte_inputs
from aks.sve_byte_dot import operands
from test_auto_schedule import TARGET, offline_compiler


class StreamedByteInputTests(unittest.TestCase):
    def test_byte_fields_share_a_single_word_load(self):
        x = input_tensor('x', (3, 65), 'i32')
        lo = (x >> 2) & 31
        hi = (x >> 24) & 255
        for dtype in ('i8', 'u8'):
            graph = Kernel('fields', ((lo ^ hi) + (lo * hi)).cast(dtype))
            for backend in ('c', 'llvm'):
                cc = offline_compiler()
                schedule, _ = plan_source(graph, cc, TARGET, backend, None,
                                          allow_host_queries=False)
                source, _, metadata = cc._source(graph, backend, schedule, TARGET)
                if backend == 'llvm':
                    loads = [line for line in source.splitlines()
                             if 'call ' in line and 'sve.ld4.sret' in line]
                    self.assertEqual(len(loads), 1)
                else:
                    self.assertEqual(source.count('svld4_u8('), 1)
                self.assertEqual(metadata['workspace_bytes'], 0)

    def test_field_selection_requires_each_shifted_field_to_fit_one_byte(self):
        from aks.sve_word_fields import fields
        x = input_tensor('x', (65,), 'i32')
        lo = x & 255
        for expr in (lo + ((x >> 7) & 3), lo + ((x >> 31) & 3), lo * lo):
            self.assertIsNone(fields(expr.cast('i8')))
        self.assertIsNone(fields((lo + ((x >> 16) & 255)).cast('f32')))

    def test_widened_absolute_differences_use_unsigned_magnitudes(self):
        for dtype in ('i8', 'u8'):
            a = input_tensor('a', (139,), dtype).cast('i32')
            b = input_tensor('b', (139,), dtype).cast('i32')
            g = Kernel('distance', (a-b).abs().sum(0))
            for backend in ('c', 'llvm'):
                cc = offline_compiler()
                s, stages = plan_source(g, cc, TARGET, backend, None, allow_host_queries=False)
                self.assertIsNone(stages)
                source, _, md = cc._source(g, backend, s, TARGET)
                if backend == 'c':
                    self.assertIn('svabd_s8_z' if dtype == 'i8' else 'svabd_u8_z', source)
                    self.assertIn('svdot_u32', source)
                else:
                    self.assertIn('sve.sabd.' if dtype == 'i8' else 'sve.uabd.', source)
                    self.assertIn('sve.udot.', source)
                self.assertEqual(md['workspace_bytes'], 0)

    def test_byte_difference_excludes_mixed_signedness_and_rounded_products(self):
        from aks.sve_byte_sum import _byte_terms
        x = input_tensor('x', (71,), 'i8').cast('i32')
        y = input_tensor('y', (71,), 'u8').cast('i32')
        self.assertIsNone(_byte_terms((x - y).abs()))
        self.assertIsNone(_byte_terms((x + 1) * x))

    def test_permuted_inputs_stay_vectorized_without_widened_panels(self):
        for dtype, rows, cols in (('i8', 109, 43), ('u8', 2**20 + 3, 385)):
            x = input_tensor('x', (rows, cols), dtype)
            y = input_tensor('y', (rows,), dtype)
            values = x.cast('i32').transpose(1, 0) * y.cast('i32')
            graph = Kernel('projection', values.sum(1))
            self.assertEqual(streamed_byte_inputs(graph), {x, y})
            for backend in ('c', 'llvm'):
                cc = offline_compiler()
                sched, stages = plan_source(graph, cc, TARGET, backend, None,
                                            allow_host_queries=False)
                self.assertIsNone(stages)
                self.assertEqual(sched.matrix_engine, 'sve')
                src, _, md = cc._source(graph, backend, sched, TARGET)
                self.assertLessEqual(md['workspace_bytes'], ((cols * 4 + 63) // 64) * 64)
                self.assertIn('svld1' if backend == 'c' else 'vscale', src)

    def test_natural_axis_and_multiple_views_do_not_select_policy(self):
        a = input_tensor('a', (45, 45), 'u8').cast('i32')
        self.assertFalse(streamed_byte_inputs(Kernel('natural', a.sum(1))))
        self.assertFalse(streamed_byte_inputs(Kernel('mixed', (a + a.transpose(1, 0)).sum(1))))

    def test_byte_dots_follow_the_reduction_coordinates(self):
        for dtype, axis in (('i8', 0), ('u8', 1)):
            a = input_tensor('a', (101, 137), dtype).cast('i32')
            b = input_tensor('b', (101,), dtype).cast('i32')
            terms = b.reshape(101, 1) * a if axis == 0 else a.transpose(1, 0) * b
            graph = Kernel('weighted', terms.sum(axis, keepdims=True))
            self.assertIsNotNone(operands(graph))
            for backend in ('c', 'llvm'):
                compiler = offline_compiler()
                sched, _ = plan_source(graph, compiler, TARGET, backend, None, allow_host_queries=False)
                source, _, _ = compiler._source(graph, backend, sched, TARGET)
                op = ('svdot_s32' if dtype == 'i8' else 'svdot_u32') if backend == 'c' else (
                    'sve.sdot' if dtype == 'i8' else 'sve.udot')
                self.assertIn(op, source)

    def test_byte_dots_require_unmodified_matching_byte_values(self):
        x = input_tensor('x', (143, 125), 'u8').transpose(1, 0).cast('i32')
        y = input_tensor('y', (143,), 'u8').cast('i32')
        s = input_tensor('s', (143,), 'i8').cast('i32')
        for product in ((x + 1) * y, x * s, x * x, x * y.cast('i8').cast('i32')):
            self.assertIsNone(operands(Kernel('other', product.sum(1))))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_byte_dot_tail_and_rebound_strides(self):
        from aks import Target
        from aks.runtime import Compiler
        rng = np.random.default_rng(8191)
        for dtype, array_type in (('i8', np.int8), ('u8', np.uint8)):
            a = input_tensor('a', (101, 137), dtype)
            b = input_tensor('b', (101,), dtype)
            graph = Kernel('byte_projection', (a.cast('i32').transpose(1, 0) * b.cast('i32')).sum(1))
            x = rng.integers(0, 256, a.shape, dtype=np.uint8).view(array_type)
            y = rng.integers(0, 256, b.shape, dtype=np.uint8).view(array_type)
            for backend in ('c', 'llvm'):
                compiler = Compiler()
                sched, _ = plan_source(graph, compiler, Target.host(), backend, None)
                exe = compiler.build(graph, backend=backend, schedule=sched).native(compiler)
                for matrix, weights in ((x, y), (x[::-1], y), (x[:, ::-1], y), (x, y[::-1]),
                                        (np.asfortranarray(x), np.broadcast_to(y[:1], y.shape))):
                    out = np.full(139, 831, 'i4')
                    exe.prepare(a=matrix, b=weights, outputs=(out[1:-1],))()
                    np.testing.assert_array_equal(out[1:-1], matrix.astype('i4').T @ weights.astype('i4'))
                    np.testing.assert_array_equal(out[[0, -1]], [831, 831])
