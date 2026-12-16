"""Shared immutable matrix layouts survive bounded nested loop captures."""
from dataclasses import replace
from contextlib import ExitStack
import os
from pathlib import Path
import unittest

from aks import Buffer, input_tensor, kernel, load_block, program_id, store_block
from aks.grid_context import grid_scope
from aks.grid_shared_packing import lower, plan
from aks.source_memory import buffer_input
from test_auto_schedule import TARGET
from test_region_sme_packed import schedule_for


def nested_projection(x: Buffer, weights: Buffer, output: Buffer, steps, repeats, dtype):
    group, first = program_id(1), program_id(0) * 16
    value = load_block(x, (group, first, 0), (1, 16, 32)).reshape(16, 32)
    for step in range(steps):
        weight = load_block(weights, (group, step, 0, 0), (1, 1, 32, 32)).reshape(32, 32)
        for repeat in range(repeats):
            if dtype == 'i8':
                operand = value.cast(dtype, rounding='nearest_even', saturate=True)
            else:
                operand = value.cast(dtype)
            value = (operand @ weight).cast('f32') * .125
    store_block(output, (group, first, 0), value.reshape(1, 16, 32))


class SharedNestedTests(unittest.TestCase):
    def test_unproved_inner_trip_counts_decline_sharing(self):
        for repeats in (0, input_tensor('repeats', (), 'i32')):
            with grid_scope((9, 16)):
                graph = kernel(nested_projection).trace(buffer_input('x', (16, 139, 32)),
                    buffer_input('weights', (16, 3, 32, 32), 'bf16'),
                    buffer_input('output', (16, 139, 32)), 3, repeats, 'bf16')
            self.assertEqual(plan(graph, (9, 16)), ())

    def test_bounded_capture_layouts(self):
        for dtype in ('bf16', 'f16', 'i8', 'f32'):
            with grid_scope((9, 16)):
                graph = kernel(nested_projection).trace(buffer_input('x', (16, 139, 32)),
                    buffer_input('weights', (16, 3, 32, 32), dtype),
                    buffer_input('output', (16, 139, 32)), 3, 2, dtype)
            for workers in ((4,) if dtype == 'f32' else (None, 4)):
                stages = lower(graph, schedule_for(dtype), TARGET, (9, 16), domain_workers=workers)
                self.assertIsNotNone(stages)
                self.assertEqual(len(stages.reads), 1)
                self.assertTrue(stages.reads[0].layout.captures)
                self.assertEqual(stages.domain_axes, (1,) if workers else ())

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_fresh_inputs_shared_vs_private(self):
        import numpy as np
        from aks import CpuTopology, bfloat16_dtype, jit
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.grid_shared_launch import compile_shared_grid
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'shared-nested'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(311031)
        with NativePool(4, cpus=CpuTopology.host().select(4, policy='single-numa'), compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                for dtype, storage in (('bf16', bfloat16_dtype()), ('f16', 'f2'), ('i8', 'i1'), ('f32', 'f4')):
                    with self.subTest(backend=backend, dtype=dtype), ExitStack() as stack:
                        x = guarded_copy(rng.integers(-2, 3, (16, 139, 32)).astype('f4'))
                        w = guarded_copy(rng.integers(-1, 2, (16, 3, 32, 32)).astype(storage))
                        out = guarded_empty(x.array.shape, 'f4')
                        fn = stack.enter_context(jit(nested_projection, compiler=compiler, pool=pool, backend=backend))
                        args = (x.array, w.array, out.array, 3, 2, dtype)
                        ordinary = replace(fn[(9, 16)].compile(*args), _shared=None)
                        baseline = stack.enter_context(ordinary.prepare(*args))
                        for workers in ((4,) if dtype == 'f32' else (None, 4)):
                            stages = lower(ordinary.kernel, ordinary.core.schedule, pool.target,
                                           ordinary.grid, domain_workers=workers)
                            self.assertIsNotNone(stages)
                            compiled = compile_shared_grid(ordinary, _plan=stages)
                            scratch = guarded_empty(compiled.workspace_bytes + 4, 'u1')
                            call = stack.enter_context(compiled.prepare(*args, workspace=scratch.array[4:]))
                            for replay in range(2):
                                baseline()
                                expected = out.array.copy()
                                out.array.fill(np.nan)
                                scratch.array.fill(173)
                                call()
                                np.testing.assert_array_equal(out.array.view('u4'), expected.view('u4'))
                                x.array[...] *= -1
                                w.array[...] = -w.array
                                for guard in (x, w, out, scratch):
                                    guard.check()


if __name__ == '__main__':
    unittest.main()
