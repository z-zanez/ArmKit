"""Reassociated partial sums retain public shapes, tails, and exportability."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, jit, load_function
from aks.jit import _plan_source
from aks.parallel_reduction import default_reduction_plan
from test_auto_schedule import TARGET, offline_compiler


def dot(x, y):
    return (x * y).sum(order='reassociated')


def norm(x):
    return (x * x).sum(order='reassociated').sqrt()


def kept(x, bias):
    result = x.abs().sum(keepdims=True, order='reassociated')
    return result + bias, result * .5


class ReductionPlanTests(unittest.TestCase):
    def test_geometry_tail_and_no_execution(self):
        compiler = offline_compiler()
        for backend in ('llvm', 'c'):
            for size in (1048576, 1048593):
                x, y = input_tensor('x', (size,)), input_tensor('y', (size,))
                kernel = Kernel('dot', dot(x, y))
                original = kernel.to_json()
                with patch('subprocess.run', side_effect=AssertionError('planner executed')):
                    _, plan = _plan_source(kernel, compiler, TARGET, backend, None, workers=32)
                self.assertIsNotNone(plan)
                self.assertEqual(len(plan.stages), 2 if size == 1048576 else 3)
                self.assertEqual(plan.stages[0].schedule.threads, 32)
                self.assertEqual(plan.stages[0].kernel.outputs[0].shape, (32,))
                self.assertTrue(all(stage.schedule.threads == 1 for stage in plan.stages[1:]))
                base, _ = _plan_source(kernel, compiler, TARGET, backend, None)
                serial = compiler.inspect(kernel, schedule=base, target=TARGET, backend=backend)
                # Existing stride fallbacks reserve input-sized scratch even
                # when contiguous reads bypass preparation at execution time.
                self.assertLessEqual(plan.intermediate_layout[1], 256)
                self.assertLess(plan.workspace_bytes, serial.workspace_bytes + 65536)
                self.assertEqual(kernel.to_json(), original)
                arrays = dict(x=np.full(size, .125, 'f4'), y=np.full(size, -.25, 'f4'))
                np.testing.assert_array_equal(plan.kernel.interpret(**arrays)[0], -size / 32)

    def test_order_small_work_explicit_grid_and_rejection(self):
        compiler = offline_compiler()
        for size in (0, 16, 262144, 1048576):
            x = input_tensor('x', (size,))
            for order in ('ordered', 'reassociated'):
                _, plan = _plan_source(Kernel('sum', x.sum(order=order)), compiler,
                                      TARGET, 'llvm', None, workers=32)
                self.assertEqual(plan is not None, order == 'reassociated' and size == 1048576)
        x = input_tensor('x', (1048576,))
        kernel = Kernel('norm', norm(x))
        for schedule, grid, workers in ((Schedule(), False, 32), (None, True, 32), (None, False, 1)):
            _, plan = _plan_source(kernel, compiler, TARGET, 'llvm', schedule, workers=workers, task_grid=grid)
            self.assertIsNone(plan)
        schedule = Schedule(matrix_engine='sve', tile=(1, 64, 1))
        options = dict(compiler=compiler, target=TARGET, backend='llvm', workers=32)
        for error in (ValueError('unsupported'), NotImplementedError('unsupported')):
            with patch.object(compiler, 'inspect_group', side_effect=error):
                self.assertIsNone(default_reduction_plan(kernel, schedule, **options))
        with patch.object(compiler, 'inspect_group', side_effect=RuntimeError('compiler defect')):
            with self.assertRaisesRegex(RuntimeError, 'compiler defect'):
                default_reduction_plan(kernel, schedule, **options)

    def test_keepdims_outputs_collision_and_budget_scaling(self):
        compiler = offline_compiler()
        for bits in (128, 256, 512):
            target = replace(TARGET, sve_bits=bits)
            size = max(65536, 2048 * (bits // 32) * 4) + 3
            x, bias = input_tensor('_aks_partial_3', (size,)), input_tensor('bias', ())
            kernel = Kernel('kept', kept(x, bias))
            _, plan = _plan_source(kernel, compiler, target, 'llvm', None, workers=4)
            self.assertIsNotNone(plan)
            self.assertEqual(tuple(n.shape for n in plan.kernel.outputs), ((1,), (1,)))
            self.assertEqual({n.attr('name') for n in plan.kernel.inputs}, {'_aks_partial_3', 'bias'})


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires LX2 allocation')
class NativeReductionTests(unittest.TestCase):
    def test_values_layouts_replay_guards_and_export(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler()
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'partial-reduction'
        root.mkdir(parents=True, exist_ok=False)
        for backend in ('llvm', 'c'):
            with NativePool(4, compiler=compiler) as pool:
                for size in (131072, 131089):
                    for stride in (1, -1, 2):
                        x = np.full(size * abs(stride), .125, 'f4')[::stride]
                        y = np.full(size, -.25, 'f4')
                        with jit(dot, compiler=compiler, backend=backend, pool=pool) as function:
                            compiled = function.compile(x, y)
                            self.assertIsNone(compiled.schedule)
                            out = guarded_empty((), 'f4')
                            scratch = guarded_empty((compiled.workspace_bytes,), 'u1')
                            with compiled.prepare(x, y, outputs=out.array, workspace=scratch.array) as call:
                                for value in (.125, -.5):
                                    x[...] = value
                                    np.testing.assert_array_equal(call(), size * value * -.25)
                                    out.check(); scratch.check()
                                bundle = call.export(root / f'{backend}-{size}-{stride}')
                            with patch.object(Compiler, '__init__', side_effect=AssertionError('compile on load')):
                                with load_function(bundle, pool=pool) as loaded:
                                    np.testing.assert_array_equal(loaded(x, y), size / 8)

    def test_random_epilogues_and_special_values(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        rng = np.random.default_rng(51011)
        for backend in ('llvm', 'c'):
            with NativePool(4, compiler=compiler) as pool:
                x = rng.uniform(-1, 1, 131089).astype('f4')
                y = rng.uniform(-1, 1, x.size).astype('f4')
                with jit(dot, compiler=compiler, backend=backend, pool=pool) as function:
                    expected = np.sum((x * y).astype('f8'))
                    np.testing.assert_allclose(function(x, y), expected, rtol=3e-5, atol=1e-3)
                with jit(norm, compiler=compiler, backend=backend, pool=pool) as function:
                    np.testing.assert_allclose(function(x), np.sqrt(np.sum(x.astype('f8') ** 2)), rtol=3e-6)
                    for value in (0, np.inf, np.nan):
                        x.fill(0); x[-1] = value
                        result = function(x)
                        if np.isnan(value): self.assertTrue(np.isnan(result))
                        else: self.assertEqual(result, value)
                x.fill(-.125)
                bias = np.array(.5, dtype='f4')
                with jit(kept, compiler=compiler, backend=backend, pool=pool) as function:
                    a, b = function(x, bias)
                    np.testing.assert_array_equal(a, x.size / 8 + .5)
                    np.testing.assert_array_equal(b, x.size / 16)


if __name__ == '__main__': unittest.main()
