"""Default independent-output partitioning, including native aliasing and export."""
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, jit, load_function
from aks.auto_schedule import _default_parallel_schedule
from aks.jit import _plan_source
from test_auto_schedule import TARGET, offline_compiler


def affine(x, y, alpha):
    return alpha * x + y


def pair(x, bias):
    return x + bias, x * .5


class DefaultPointwiseTests(unittest.TestCase):
    def test_shifted_read_work_and_small_domain(self):
        compiler = offline_compiler()
        for rows, cols, workers in ((257, 513, 32), (31, 39, 1)):
            a, b = (input_tensor(name, (rows+2, cols+2), 'f64') for name in ('a', 'b'))
            du = a[2:, 1:-1] - a[:-2, 1:-1]
            dv = b[1:-1, 2:] - b[1:-1, :-2]
            kernel = Kernel('cross', du * dv)
            for backend in ('c', 'llvm'):
                selected, _ = _plan_source(kernel, compiler, TARGET, backend, None, workers=32)
                self.assertEqual(selected.threads, workers)

    def test_shape_budget_and_arithmetic_preserved(self):
        compiler = offline_compiler()
        for backend in ('c', 'llvm'):
            for shape in ((1048576,), (1024, 1024), (1, 1048576)):
                x = input_tensor('x', shape)
                kernel = Kernel('affine', (x * .5 + 1, x.abs()))
                original = kernel.to_json()
                base, _ = _plan_source(kernel, compiler, TARGET, backend, None)
                selected, composition = _plan_source(kernel, compiler, TARGET, backend, None, workers=32)
                self.assertIsNone(composition)
                self.assertEqual(selected.threads, 32)
                self.assertEqual(replace(selected, threads=1, task_axis=0, task_rows=0,
                    task_policy=base.task_policy), base)
                self.assertEqual(kernel.to_json(), original)
                compiler.inspect(kernel, schedule=selected, target=TARGET, backend=backend)

    def test_architecture_scaled_floor(self):
        compiler = offline_compiler()
        for bits in (128, 256, 512):
            target = replace(TARGET, sve_bits=bits)
            for workers in (4, 32):
                threshold = max(65536, 2048 * (bits // 32) * workers)
                for size in (0, 1, threshold - 1, threshold, threshold + 17):
                    # Single-stream arithmetic has its own partial-team policy.
                    x, y = input_tensor('x', (size,)), input_tensor('y', (size,))
                    kernel = Kernel('add', x + y)
                    selected, _ = _plan_source(kernel, compiler, target, 'llvm', None, workers=workers)
                    self.assertEqual(selected.threads, workers if size >= threshold else 1)

    def test_reductions_explicit_policies_and_grid_unchanged(self):
        compiler = offline_compiler()
        x = input_tensor('x', (1048576,))
        selected, composition = _plan_source(Kernel('reduce', x.sum(order='ordered')), compiler,
                                             TARGET, 'llvm', None, workers=32)
        self.assertEqual(selected.threads, 1)
        self.assertIsNone(composition)
        kernel = Kernel('pointwise', x + 1)
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        self.assertEqual(_plan_source(kernel, compiler, TARGET, 'llvm', schedule, workers=32),
                         (schedule, None))
        selected, _ = _plan_source(kernel, compiler, TARGET, 'llvm', None, workers=32, task_grid=True)
        self.assertEqual(selected.threads, 1)

    def test_broadcast_views_and_workspace_fallback(self):
        compiler = offline_compiler()
        x = input_tensor('x', (1024, 1024))
        bias = input_tensor('bias', (1024,))
        for expr in (x.T + bias, (x * .5).reshape(512, 2048), x[:, ::-1] + bias):
            kernel = Kernel('view', expr)
            selected, _ = _plan_source(kernel, compiler, TARGET, 'llvm', None, workers=32)
            self.assertEqual(selected.threads, 32)
        kernel = Kernel('large', x + bias)
        base, _ = _plan_source(kernel, compiler, TARGET, 'llvm', None)
        options = dict(compiler=compiler, target=TARGET, backend='llvm', workers=32)
        for error in (ValueError('unsupported'), NotImplementedError('unsupported')):
            with patch.object(compiler, 'inspect', side_effect=error):
                self.assertEqual(_default_parallel_schedule(kernel, base, **options), base)
        with patch.object(compiler, 'inspect', return_value=SimpleNamespace(workspace_bytes=1 << 31)):
            self.assertEqual(_default_parallel_schedule(kernel, base, **options), base)
        with patch.object(compiler, 'inspect', side_effect=RuntimeError('compiler defect')):
            with self.assertRaisesRegex(RuntimeError, 'compiler defect'):
                _default_parallel_schedule(kernel, base, **options)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires LX2 allocation')
class NativePointwiseTests(unittest.TestCase):
    def test_layout_alias_replay_and_export(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler()
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'default-pointwise'
        root.mkdir(parents=True, exist_ok=False)
        for backend in ('llvm', 'c'):
            with NativePool(4, compiler=compiler) as pool:
                for layout in ('C', 'F', 'negative'):
                    x = np.ones((513, 263), dtype='f4', order='F' if layout == 'F' else 'C')
                    if layout == 'negative':
                        x = x[::-1, ::-1]
                    out = guarded_empty(x.shape, 'f4')
                    alpha = np.array(.5, dtype='f4')
                    with jit(affine, compiler=compiler, backend=backend, pool=pool) as function:
                        compiled = function.compile(x, out.array, alpha)
                        self.assertEqual(compiled.schedule.threads, 4)
                        workspace = guarded_empty((compiled.workspace_bytes,), 'u1')
                        with compiled.prepare(x, out.array, alpha, outputs=out.array,
                                              workspace=workspace.array) as call:
                            for value in (-2, 3):
                                x[...] = value
                                out.array[...] = 1
                                np.testing.assert_array_equal(call(), 1 + .5 * value)
                                out.check()
                                workspace.check()
                        bundle = compiled.export(root / f'{backend}-{layout}')
                        out.array[...] = 2
                        with patch.object(Compiler, '__init__', side_effect=AssertionError('compile on load')):
                            with load_function(bundle, pool=pool) as loaded:
                                np.testing.assert_array_equal(loaded(x, out.array, alpha), 3.5)

    def test_multiple_outputs_broadcast_and_nonleading_axis(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        for backend in ('llvm', 'c'):
            with NativePool(4, compiler=compiler) as pool:
                for shape in ((513, 263), (1, 131089)):
                    x = np.full(shape, -2, dtype='f4')
                    bias = np.arange(shape[-1], dtype='f4') / 4
                    with jit(pair, compiler=compiler, backend=backend, pool=pool) as function:
                        compiled = function.compile(x, bias)
                        self.assertEqual(compiled.schedule.threads, 4)
                        for value in (-2, 4):
                            x[...] = value
                            a, b = function(x, bias)
                            np.testing.assert_array_equal(a, x + bias)
                            np.testing.assert_array_equal(b, x * .5)


if __name__ == '__main__':
    unittest.main()
