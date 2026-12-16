"""Row-local statistics must preserve coordinates, order and output contracts."""

from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.sve_row_fusion import row_fusion_shape
from test_sve_axis_reduction import TARGET, SCHEDULE, exact_equal as ordinary_equal, instructions, values


def exact_equal(actual, expected):
    if expected.dtype.name == 'bfloat16':
        # NumPy's custom-dtype equality does not treat BF16 NaNs as equal.
        np.testing.assert_array_equal(actual.astype('f4'), expected.astype('f4'))
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(actual.view('u2')[finite], expected.view('u2')[finite])
    else:
        ordinary_equal(actual, expected)


@contextmanager
def preceding_rows():
    with patch('aks.sve_row_fusion.lower_row_fusion', return_value=None):
        yield




def graph(shape, dtype='f32', kind='center'):
    x = input_tensor('x', shape, dtype)
    total = x.sum(-1, True, order='ordered')
    if kind == 'softmax':
        exponent = (x - x.max(-1, True)).exp()
        result = exponent / exponent.sum(-1, True, order='ordered')
    elif kind == 'layernorm':
        centered = x - total / max(shape[-1], 1)
        result = centered / ((centered * centered).sum(-1, True, order='ordered') / max(shape[-1], 1) + .125).sqrt()
    elif kind == 'rms':
        result = x / ((x * x).sum(-1, True, order='ordered') / max(shape[-1], 1) + .125).sqrt()
    elif kind == 'extrema':
        result = (x - x.min(-1, True)) / (x.max(-1, True) + 2)
    elif kind == 'reassociated':
        result = x - x.sum(-1, True, order='reassociated')
    else:
        result = (x.cast(total.dtype) - total).cast(x.dtype)
    return Kernel('row_statistics', (result, total, total.reshape(shape[:-1])))


def source_softmax(x):
    exponent = (x - x.max(axis=-1, keepdims=True)).exp()
    return (exponent / exponent.sum(axis=-1, keepdims=True, order='ordered'),)


class RowFusionTests(unittest.TestCase):


    def test_coordinate_proof_rejects_column_broadcast(self):
        x = input_tensor('x', (7, 7), 'f32')
        for result in (x - x.sum(1, order='ordered'), x - x.sum(1, True, order='ordered').T,
                       (x - x.sum(1, True, order='ordered')).T):
            kernel = Kernel('wrong_row', result)
            self.assertIsNone(row_fusion_shape(kernel))
            with preceding_rows():
                old = lower_sve(kernel, SCHEDULE, TARGET)
            new = lower_sve(kernel, SCHEDULE, TARGET)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(old), emitter().emit(new))
        for result in (x - x.sum(1, True, order='ordered'), x - x.sum(1, order='ordered').reshape((7, 1)),
                       x - x.sum(1, order='ordered').reshape((1, 7)).T):
            self.assertEqual(row_fusion_shape(Kernel('same_row', result)), x.shape)

    def test_prefix_broadcast_and_dependent_statistics(self):
        x = input_tensor('x', (3, 3, 3), 'f32')
        for statistic in (x.sum(2, order='ordered'), x.sum(2, True, order='ordered').transpose(1, 0, 2)):
            self.assertIsNone(row_fusion_shape(Kernel('wrong_prefix', x - statistic)))
        for kind in ('softmax', 'layernorm', 'rms', 'extrema', 'reassociated'):
            self.assertEqual(row_fusion_shape(graph((2, 3, 17), kind=kind)), (2, 3, 17))

    def test_unsupported_regions_maps_and_mixed_axes_keep_fallback(self):
        from aks import for_loop
        x = input_tensor('x', (7, 7), 'f32')
        for kernel in (Kernel('statistics_only', x.sum(1, order='ordered')),
                       Kernel('mixed_axes', x - x.sum(1, True, order='ordered') - x.sum(0, True, order='ordered')),
                       Kernel('scan', x - x.cumsum(1).sum(1, True, order='ordered')),
                       Kernel('indexed', x - x[:, ::-1].sum(1, True, order='ordered')),
                       Kernel('loop', for_loop(2, x, lambda i, s: s - s.sum(1, True, order='ordered'))),
                       Kernel('reshape_map', x - x.reshape((1, 49)).sum(1, True, order='ordered'))):
            self.assertIsNone(row_fusion_shape(kernel))
        reductions = [((x + i).sum(1, True, order='ordered')) for i in range(9)]
        self.assertIsNone(row_fusion_shape(Kernel('bounded', (x - reductions[0], *reductions))))

    def test_emitters_types_widths_tails_and_empty(self):
        from llvmlite import binding
        for bits in (128, 384, 512, 2048):
            target = replace(TARGET, sve_bits=bits)
            schedule = replace(SCHEDULE, tile=(2, bits // 16, 1))
            for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
                for shape in ((17,), (3, 17), (2, 3, 17), (3, 1), (3, 0), (0, 17)):
                    with self.subTest(bits=bits, dtype=dtype, shape=shape):
                        kernel = graph(shape, dtype)
                        program = lower_sve(kernel, schedule, target)
                        VectorCEmitter().emit(program)
                        binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
