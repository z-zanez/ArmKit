"""Compact physical rows survive views into a matrix right operand."""
from contextlib import ExitStack, nullcontext
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import (Buffer, FunctionBundle, Kernel, Tile, bfloat16_dtype, input_tensor,
                 jit, load_block, program_id, store_block)
from aks.consumer_packing import select_operands
from aks.region_operands import operand_consumers
from aks.runtime import Compiler
from aks.testing import guarded_copy, guarded_empty


def driver_for(graph):
    return SimpleNamespace(
        compact_operands={}, resident_matrices={}, packing_outputs=set(graph.outputs),
        target=SimpleNamespace(sve_bits=512, sme_bits=512),
        packing_consumers=operand_consumers(graph.nodes), packing_once=set(),
        packed_read_operands={}, completed_capture_effect=lambda _: False)


def composed(x: Buffer, b: Buffer, c: Buffer, out: Buffer, count,
             precision='f16', view='half', epilogue=False):
    value = load_block(x, (0, 0), x.shape)
    weight = load_block(b, (0, 0), b.shape)
    projection = load_block(c, (0, 0), c.shape)
    for i in range(count):
        if epilogue:
            p = (value.cast(precision) @ weight) * .5
        else:
            p = (value * .01).exp()
        if view == 'float':
            operand = p.transpose(1, 0).cast(precision)
        elif view == 'reshape':
            operand = p.reshape(1, x.shape[0], x.shape[1]).cast(precision)
            operand = operand.reshape(x.shape[0], x.shape[1]).transpose(1, 0)
        else:
            operand = p.cast(precision).transpose(1, 0)
        value = (projection @ operand).transpose(1, 0)
        if not epilogue:
            value = value + p.sum(1, keepdims=True) * .001
    store_block(out, (0, 0), value)


def projection(x: Buffer, b: Buffer, out: Buffer, rows=Tile('out', 2), precision='f16'):
    head, first = program_id(1), program_id(0) * rows
    width, height = x.shape[2], b.shape[1]
    value = load_block(x, (head, first, 0), (1, rows, width)).reshape(rows, width)
    weight = load_block(b, (head, 0, 0), (1, height, width)).reshape(height, width)
    p = (value * .01).exp()
    total = p.sum(1, keepdims=True)
    result = weight @ p.cast(precision).transpose(1, 0) + total.transpose(1, 0) * .001
    store_block(out, (head, 0, first), result.reshape(1, height, rows))


def launch(meta):
    return ((meta['out'].shape[2] + meta['rows'] - 1) // meta['rows'],
            meta['out'].shape[0])


class CompactRightTests(unittest.TestCase):
    def test_views_preserve_physical_rows(self):
        for dtype in ('f16', 'bf16'):
            for width in (32, 33):
                p = input_tensor('x', (17, width)).exp()
                total = p.sum(1, keepdims=True)
                for operand in (
                    p.transpose(1, 0).cast(dtype),
                    p.reshape(1, 17, width).cast(dtype).reshape(17, width).transpose(1, 0),
                    p.cast(dtype).transpose(1, 0).transpose(1, 0).transpose(1, 0),
                ):
                    product = input_tensor('w', (19, width), dtype) @ operand
                    graph = Kernel('views', (product, total))
                    driver = driver_for(graph)
                    self.assertEqual(select_operands(driver, (total,), p), (operand,))
                    driver.packing_once = {operand}
                    self.assertIsNone(select_operands(driver, (total,), p))

    def test_mixed_consumers_and_invalid_orientations(self):
        p = input_tensor('x', (17, 33)).exp()
        q = p.cast('f16')
        transposed = q.transpose(1, 0)
        total = p.sum(1, keepdims=True)
        left = q @ input_tensor('a', (33, 19), 'f16')
        right = input_tensor('b', (19, 33), 'f16') @ transposed
        cases = (
            ((left, right, total), {q, transposed}),
            ((right, total), {transposed}),
            ((transposed @ input_tensor('c', (17, 19), 'f16'), total), None),
            ((input_tensor('d', (19, 17), 'f16') @ q, total), None),
            ((right, total, p + p), None),
            ((right, total, transposed), None),
        )
        for outputs, expected in cases:
            driver = driver_for(Kernel('selection', outputs))
            actual = select_operands(driver, (total,), p)
            self.assertEqual(None if actual is None else set(actual), expected)

    def test_dense_epilogues_require_even_width(self):
        for width in (32, 33):
            p = input_tensor('x', (17, width)).exp()
            operand = p.cast('f16')
            graph = Kernel('epilogue', operand @ input_tensor('w', (width, 19), 'f16'))
            self.assertEqual(select_operands(driver_for(graph), (), p),
                             (operand,) if width % 2 == 0 else None)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeCompactRightTests(unittest.TestCase):
    def test_views_loops_and_matrix_epilogues(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'compact-right')
        rng = np.random.default_rng(26110803)
        for backend in ('c', 'llvm'):
            for dtype in ('f16', 'bf16'):
                half = 'f2' if dtype == 'f16' else bfloat16_dtype()
                for width, view, epilogue in ((33, 'float', False), (32, 'reshape', False),
                                              (33, 'half', True), (32, 'float', True)):
                    x = guarded_copy(rng.normal(0, .2, (17, width)).astype('f4'))
                    b = guarded_copy(rng.normal(0, .01, (width, width)).astype(half))
                    c = guarded_copy(rng.normal(0, .01, (width, width)).astype(half))
                    count = np.array(1, 'i4')
                    with ExitStack() as stack:
                        calls, outputs = [], []
                        for active in (False, True):
                            out = guarded_empty(x.array.shape, 'f4')
                            with nullcontext() if active else patch(
                                    'aks.consumer_packing.select_operands', return_value=None):
                                fn = stack.enter_context(jit(composed, compiler=compiler, backend=backend))
                                calls.append(stack.enter_context(fn.prepare(
                                    x.array, b.array, c.array, out.array, count,
                                    precision=dtype, view=view, epilogue=epilogue)))
                            outputs.append(out)
                        for trips in (0, 1, 3):
                            count[...] = trips
                            x.array[:] = rng.normal(0, .2, x.array.shape)
                            for call in calls:
                                call()
                            np.testing.assert_array_equal(
                                outputs[0].array.view('u4'), outputs[1].array.view('u4'))
                            expected = x.array.astype('f8')
                            for _ in range(trips):
                                p = (expected.astype(half).astype('f8') @ b.array.astype('f8') * .5
                                     if epilogue else np.exp(expected * .01))
                                expected = p.astype(half).astype('f8') @ c.array.astype('f8').T
                                if not epilogue:
                                    expected += p.sum(1, keepdims=True) * .001
                                expected = expected.astype('f4').astype('f8')
                            np.testing.assert_allclose(outputs[1].array, expected, rtol=.01, atol=5e-4)
                            for allocation in (x, b, c, *outputs):
                                allocation.check()

    def test_grid_export_without_compilation(self):
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'compact-right-export'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(26110804)
        for backend in ('c', 'llvm'):
            for dtype in ('f16', 'bf16'):
                half = 'f2' if dtype == 'f16' else bfloat16_dtype()
                x = rng.normal(0, .2, (2, 129, 67)).astype('f4')
                b = rng.normal(0, .01, (2, 35, 67)).astype(half)
                out = np.empty((2, 35, 129), 'f4')
                with jit(projection, compiler=compiler, backend=backend) as fn:
                    exe = fn[launch].compile(x, b, out, precision=dtype)
                    exe(x, b, out, precision=dtype)
                    path = exe.export(root / f'{backend}-{dtype}')
                    x[:] = -x
                    exe(x, b, out, precision=dtype)
                    expected = out.copy()
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('compiled')):
                        with FunctionBundle(path).load() as replay:
                            replay(x, b, out, precision=dtype)
                    np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
