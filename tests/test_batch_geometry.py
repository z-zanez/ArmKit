"""Bounded batch/M/N geometry, real lowering and independent reconstruction."""

from dataclasses import replace
from itertools import product
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, gemm_task_shapes, input_tensor, plan_schedules, tune_auto
from aks.partition import partition, _grain
from test_auto_schedule import TARGET, offline_compiler
from test_batched_matmul import reference, sample


def matrix(prefix=(2, 3), m=33, n=65, k=17, dtype='f32'):
    return Kernel('batch_geometry', input_tensor('a', prefix+(m, k), dtype)
                  @ input_tensor('b', (k, n), dtype))


def count(shape, widths):
    return math.prod((size+width-1)//width if width else 1 for size, width in zip(shape, widths))


class BatchGeometryTests(unittest.TestCase):
    def test_bounded_aligned_deterministic_axis_and_mixed_grids(self):
        schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32))
        for prefix, m, n in (((2, 3), 65, 97), ((1, 5, 1), 3, 7), ((9,), 1, 1),
                             ((1,), 193, 257), ((3, 2, 2), 17, 513)):
            kernel = matrix(prefix, m, n)
            shape = kernel.outputs[0].shape
            for threads in (2, 4, 7):
                for wave in (1, 2, 4):
                    grids = gemm_task_shapes(kernel, schedule, threads=threads, waves=(wave,))
                    self.assertEqual(grids, gemm_task_shapes(kernel, schedule, threads=threads, waves=(wave,)))
                    self.assertLessEqual(len(grids), len(shape)+3)
                    self.assertEqual(len(grids), len(set(grids)))
                    for grid in grids:
                        self.assertEqual(len(grid), len(shape))
                        self.assertGreater(count(shape, grid), 1)
                        self.assertLessEqual(count(shape, grid), threads*wave)
                        self.assertTrue(all(not w or w % t == 0 for w, t in zip(grid[-2:], schedule.tile)))
                        self.assertEqual(len(partition(kernel, replace(schedule, threads=threads, task_shape=grid)).tasks),
                                         count(shape, grid))
        grids = gemm_task_shapes(matrix((2,), 65, 97), schedule, threads=4, waves=(1,))
        self.assertTrue(any(g[0] and not any(g[1:]) for g in grids))
        self.assertTrue(any(not g[0] and any(g[1:]) for g in grids))
        self.assertTrue(any(g[0] and any(g[1:]) for g in grids))

    def test_balanced_grid_reaches_attainable_occupancy(self):
        schedule = Schedule(matrix_engine='sme', tile=(2, 3, 4))
        for prefix, m, n in (((2, 3), 7, 8), ((3,), 5, 10), ((1, 3, 2), 3, 4)):
            kernel = matrix(prefix, m, n)
            shape = kernel.outputs[0].shape
            grains = (1,)*len(prefix) + schedule.tile[:2]
            cells = tuple((s+g-1)//g for s, g in zip(shape, grains))
            for budget in (2, 3, 5, 8):
                choices = []
                for size, grain, cell in zip(shape, grains, cells):
                    choices.append([0] + [((cell+p-1)//p)*grain for p in range(2, min(cell, budget)+1)])
                maximum = max(count(shape, g) for g in product(*choices) if count(shape, g) <= budget)
                grids = gemm_task_shapes(kernel, schedule, threads=budget, waves=(1,))
                self.assertEqual(max(count(shape, g) for g in grids), maximum)

    def test_reconstruct_broadcast_views_fusion_and_multioutput(self):
        a = input_tensor('a', (2, 1, 9, 17))
        b = input_tensor('b', (1, 3, 33, 9))
        av, bv = a.transpose(0, 1, 3, 2), b.transpose(0, 1, 3, 2)
        bias = input_tensor('bias', (3, 1, 33))
        value = av @ bv
        kernel = Kernel('fused_batch_geometry', ((value+bias).relu(), value*2))
        arrays = dict(a=sample(a.shape, 'f32')[..., ::-1], b=sample(b.shape, 'f32', 311)[..., ::-1],
                      bias=sample(bias.shape, 'f32', 312))
        raw = reference(arrays['a'].transpose(0, 1, 3, 2), arrays['b'].transpose(0, 1, 3, 2))
        expected = (np.maximum(raw+arrays['bias'], 0), raw*2)
        schedule = Schedule(matrix_engine='sme', tile=(8, 16, 32), threads=4)
        for widths in gemm_task_shapes(kernel, schedule, threads=4, waves=(1, 2)):
            plan = partition(kernel, replace(schedule, task_shape=widths))
            outputs = tuple(np.zeros_like(x) for x in expected)
            coverage = np.zeros(raw.shape, 'i4')
            for task in plan.tasks:
                for out, actual in zip(outputs, task.kernel.interpret(**task.bind(arrays))):
                    plan.output_view(out, task)[...] = actual
                plan.output_view(coverage, task)[...] += 1
            np.testing.assert_array_equal(coverage, 1)
            for out, ref in zip(outputs, expected):
                np.testing.assert_allclose(out, ref, rtol=2e-6, atol=2e-6)
        self.assertEqual(_grain.cache_info().currsize, 0)

    def test_ordered_empty_composed_and_reduced_axes(self):
        schedule = Schedule(matrix_engine='sme', tile=(8, 16, 32))
        value = matrix().outputs[0]
        for axis in range(4):
            kernel = Kernel('ordered', value.cumsum(axis))
            grids = gemm_task_shapes(kernel, schedule, threads=4)
            self.assertTrue(grids)
            for grid in grids:
                self.assertEqual(grid[axis], 0)
                partition(kernel, replace(schedule, threads=4, task_shape=grid))
        for axis in range(4): value = value.cumsum(axis)
        self.assertEqual(gemm_task_shapes(Kernel('ordered_all', value), schedule, threads=4), ())
        for graph in (matrix((0, 3)), matrix(m=0), matrix(n=0), matrix((1,), 1, 1),
                      Kernel('reduced', matrix().outputs[0].sum(0)),
                      Kernel('composed', matrix().outputs[0] @ input_tensor('c', (65, 7)))):
            self.assertEqual(gemm_task_shapes(graph, schedule, threads=4), ())
        self.assertTrue(gemm_task_shapes(matrix(k=0), schedule, threads=4))
        self.assertEqual(gemm_task_shapes(matrix(), schedule, threads=1), ())
        self.assertEqual(gemm_task_shapes(matrix(), schedule, threads=4, waves=()), ())

    def test_discovery_resource_space_real_lowering_and_workspace(self):
        compiler = offline_compiler()
        kernel = matrix()
        for backend in ('llvm', 'c'):
            options = dict(compiler=compiler, target=TARGET, backend=backend, threads=4)
            base = plan_schedules(kernel, **options)
            self.assertEqual(base.report, plan_schedules(kernel, task_waves=(), **options).report)
            explicit = plan_schedules(kernel, task_waves=(1,), **options)
            # Ordinary candidates keep their order. Pipeline geometry follows
            # the requested grids instead of multiplying every launch variant.
            ordinary = lambda plan: [r for r in plan.report['candidates']
                                     if not r['configuration']['schedule'].get('k_pipeline')]
            self.assertEqual(ordinary(explicit)[:len(ordinary(base))], ordinary(base))
            plan = plan_schedules(kernel, search_space='resource-aware', **options)
            self.assertEqual(plan.report['task_geometry'], dict(version=2, waves=[1], batch_rank=2))
            self.assertTrue(plan.report['search_space']['fp32_dataflows'])
            self.assertFalse(plan.report['execution_performed'])
            rows = plan.report['candidates']
            old = [r for r in rows if r['configuration']['schedule'].get('load_ahead', 0) != 2]
            self.assertLessEqual(len(old), 12+8*(len(kernel.outputs[0].shape)+3))
            self.assertLessEqual(len(rows) - len(old), 3)
            self.assertEqual(len(plan.configurations), len(set(plan.configurations)))
            grids = [c.schedule for c in plan.configurations if c.schedule.task_shape]
            self.assertTrue(grids)
            self.assertEqual({s.shared_packing for s in grids}, {False, True})
            self.assertTrue(all(s.task_policy == 'static' for s in grids))
            self.assertTrue(any(s.task_shape[0] or s.task_shape[1] for s in grids))
            self.assertTrue(any(s.task_shape[-2] or s.task_shape[-1] for s in grids))
            bounded = plan_schedules(kernel, search_space='resource-aware', workspace_limit=0, **options)
            self.assertTrue(any(r['status'] == 'workspace-skipped' for r in bounded.report['candidates']))
            for row in bounded.report['candidates']:
                if row['status'] == 'eligible': self.assertEqual(row['estimate']['workspace_bytes'], 0)
            with self.assertRaisesRegex(ValueError, 'preparation_splits'):
                plan_schedules(kernel, task_waves=(1,), preparation_splits=(1, 2), **options)

    def test_other_types_targets_and_cache_context(self):
        compiler = offline_compiler()
        for dtype in ('i8', 'f16', 'bf16'):
            kernel = matrix((2,), 17, 33, 7, dtype)
            mode = 'sme-standard' if dtype == 'bf16' else 'strict'
            plan = plan_schedules(kernel, compiler=compiler, target=TARGET, bf16_mode=mode,
                                  threads=2, task_waves=(1,))
            self.assertTrue(any(c.schedule.task_shape and c.schedule.matrix_engine == 'sme' for c in plan.configurations))
            self.assertTrue(all(c.schedule.bf16_mode == mode for c in plan.configurations))
        for target in (Target('aarch64-linux-gnu'), Target('aarch64-linux-gnu', features=('sve',), sve_bits=256)):
            plan = plan_schedules(matrix(), compiler=compiler, target=target, threads=4, search_space='resource-aware')
            self.assertTrue(plan.configurations)
            self.assertFalse(any(c.schedule.matrix_engine == 'sme' for c in plan.configurations))
        kernel = matrix()
        arrays = {n.attr('name'): sample(n.shape, 'f32') for n in kernel.inputs}
        with patch('aks.auto_schedule.tune', return_value='selected') as tuner:
            self.assertEqual(tune_auto(kernel, arrays, compiler=compiler, target=TARGET,
                pool=SimpleNamespace(cpus=(0, 1, 2, 3)), reference=(), rtol=0, atol=0,
                environment={'test': 'batch'}, search_space='resource-aware'), 'selected')
        report = tuner.call_args.kwargs['environment']['aks_schedule_discovery']
        self.assertEqual(report['task_geometry'], dict(version=2, waves=[1], batch_rank=2))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled LX2 batch geometry validation required')
class NativeBatchGeometryTests(unittest.TestCase):
    def test_generated_grids_private_shared_and_aot(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'batch-geometry'
            compiler = Compiler(cache_dir=root/'kernels')
            for dtype in ('f32', 'i8', 'f16', 'bf16'):
                kernel = matrix((2, 3), 33, 65, 17, dtype)
                base = Schedule(matrix_engine='sme', tile=(16, 32, 32), threads=4,
                                bf16_mode='sme-standard' if dtype == 'bf16' else 'strict', output_layout='strided')
                for backend in ('c', 'llvm'):
                    with NativePool(4, cpus=CpuTopology.host().select(4), compiler=compiler) as pool:
                        for index, widths in enumerate(gemm_task_shapes(kernel, base, threads=4, waves=(1,))):
                            for shared in (False, True):
                                schedule = replace(base, task_shape=widths, shared_packing=shared)
                                exe = compiler.build(kernel, backend=backend, schedule=schedule, pool=pool)
                                arrays = {n.attr('name'): sample(n.shape, dtype, i+401)[..., ::-1]
                                          for i, n in enumerate(kernel.inputs)}
                                shape = kernel.outputs[0].shape
                                guard = np.full(math.prod(shape)*2+32, 37, kernel.outputs[0].dtype.numpy_name)
                                output = guard[16:-16:2].reshape(shape)[..., ::-1]
                                bundle = export_bundle(exe, root/f'{dtype}-{backend}-{index}-{shared}')
                                profile = compiler.inspect_gemm_execution(kernel, backend=backend,
                                    schedule=schedule, target=pool.target)
                                manifest = OperatorBundle(bundle).manifest
                                sources = lambda ids: [manifest['libraries'][i]['artifact']['metadata']['source_sha256']
                                                       for i in ids]
                                groups = [('fused', sources(manifest['children']))]
                                if shared:
                                    groups = [('prepare', sources(manifest['shared_preparation']['producers'])),
                                              ('compute', sources(manifest['children']))]
                                self.assertEqual([(g['role'], [t['source_sha256'] for t in g['tasks']])
                                                  for g in profile['groups']], groups)
                                self.assertEqual(profile['workspace_bytes'], manifest['workspace_bytes'])
                                self.assertEqual(profile['task_count'], sum(len(ids) for _, ids in groups))
                                with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT must not compile')):
                                    loaded = OperatorBundle(bundle).load(pool=pool)
                                    call = loaded.prepare_launch(**arrays, outputs=(output,))
                                    for changed in (False, True):
                                        if changed: arrays['b'][...] = 0
                                        np.testing.assert_allclose(call()[0], reference(**arrays), rtol=3e-4, atol=3e-4)
                                        np.testing.assert_array_equal(guard[:16], 37)
                                        np.testing.assert_array_equal(guard[-16:], 37)
                                        np.testing.assert_array_equal(guard[17:-16:2], 37)


if __name__ == '__main__': unittest.main()
