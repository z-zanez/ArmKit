"""Compiler-owned mixed-precision partitions, without changing numerical consent."""

from dataclasses import replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import (Kernel, Schedule, TuningConfig, block_scaled_matmul, input_tensor,
                 plan_composition, plan_schedules)
from aks.auto_schedule import _composition_alternatives
from aks.composition import ExpressionPartition
from aks.tuning import _composition_plan
from aks.transforms import common_subexpressions
from test_auto_schedule import TARGET, offline_compiler


def mixed_expression(dtype, *, second_bfloat=False, grouped=False, shape=(3, 5, 7, 2)):
    m, k, n, p = shape
    a, b = input_tensor('a', (m, k), dtype), input_tensor('b', (k, n), dtype)
    if grouped:
        sa = input_tensor('sa', (math.ceil(m/2), math.ceil(k/2)))
        sb = input_tensor('sb', (math.ceil(k/2), math.ceil(n/4)))
        first = block_scaled_matmul(a, b, sa.abs(), sb, block=(2, 4, 2))
    else:
        first = a @ b
        if dtype == 'i8':
            first = first.cast('f32') * .125
    hidden = first.relu()
    if second_bfloat:
        hidden = hidden.cast('bf16')
    c = input_tensor('c', (n, p), 'bf16' if second_bfloat else 'f32')
    return Kernel('mixed_composition', (hidden @ c, first.sum(1)))


class MixedCompositionTests(unittest.TestCase):
    def setUp(self):
        self.compiler = offline_compiler()
        self.pool = SimpleNamespace(cpus=(0, 1))

    def discover(self, kernel, backend='llvm', mode='strict', **options):
        base = plan_schedules(kernel, compiler=self.compiler, target=TARGET,
                              backend=backend, bf16_mode=mode, threads=2, **options)
        return _composition_alternatives(base, kernel, self.compiler, TARGET, self.pool)

    def test_mixed_candidates_are_bounded_and_preserve_dtypes(self):
        for backend in ('llvm', 'c'):
            for dtype, grouped in (('f16', False), ('i8', False), ('i8', True), ('bf16', False)):
                with self.subTest(backend=backend, dtype=dtype, grouped=grouped):
                    mode = 'sme-standard' if dtype == 'bf16' else 'strict'
                    kernel = mixed_expression(dtype, grouped=grouped)
                    with patch('subprocess.run', side_effect=AssertionError('planning compiled')):
                        discovered = self.discover(kernel, backend, mode)
                    configs = [c for c in discovered.configurations if c.partition is not None]
                    self.assertTrue(configs)
                    ordinary = [c for c in configs if not c.partition._reuse_scratch]
                    scratch = [c for c in configs if c.partition._reuse_scratch]
                    # Scratch placements have a separate, global search budget.
                    self.assertLessEqual(sum(not c.partition.column_major for c in ordinary), 4)
                    self.assertLessEqual(sum(bool(c.partition.column_major) for c in ordinary), 4)
                    placement = discovered.report['expression_partitions']['scratch_placements']
                    self.assertEqual(placement['max_candidates'], 4)
                    self.assertEqual(len(scratch), placement['candidates'])
                    self.assertLessEqual(len(scratch), 4)
                    self.assertTrue(any(c.partition.materialize for c in configs))
                    for config in configs:
                        self.assertEqual(TuningConfig.from_dict(config.to_dict()), config)
                        plan = _composition_plan(config, self.compiler, kernel, TARGET, self.pool)
                        dots = [(stage, node) for stage in plan.stages for node in stage.kernel.nodes
                                if node.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
                        self.assertEqual([n.args[0].dtype.value for _, n in dots], [dtype, 'f32'])
                        self.assertEqual([s.schedule.bf16_mode for s, _ in dots], [mode, 'strict'])
                        self.assertEqual(plan.kernel.to_dict(include_sources=False),
                                         common_subexpressions(kernel).to_dict(include_sources=False))
                        if grouped:
                            self.assertEqual(dots[0][1].attr('block'), (2, 4, 2))

    def test_two_bfloat_products_keep_explicit_mode_and_cast(self):
        for backend in ('llvm', 'c'):
            kernel = mixed_expression('bf16', second_bfloat=True)
            plan = self.discover(kernel, backend, 'sme-standard')
            self.assertTrue(plan.configurations)
            for config in plan.configurations:
                composition = _composition_plan(config, self.compiler, kernel, TARGET, self.pool)
                for stage in composition.stages:
                    products = [n for n in stage.kernel.nodes if n.op == 'matmul']
                    self.assertEqual(stage.schedule.bf16_mode, 'sme-standard' if products else 'strict')
                self.assertTrue(any(n.op == 'cast' and n.dtype.value == 'bf16'
                                    for s in composition.stages for n in s.kernel.nodes))

    def test_strict_bfloat_never_silently_uses_standard_sme(self):
        kernel = mixed_expression('bf16')
        for backend in ('llvm', 'c'):
            plan = self.discover(kernel, backend)
            self.assertTrue(plan.configurations)
            self.assertTrue(all(c.schedule.bf16_mode == 'strict' for c in plan.configurations))
            partitions = [c for c in plan.configurations if c.partition is not None]
            self.assertTrue(partitions)
            for config in partitions:
                composition = _composition_plan(config, self.compiler, kernel, TARGET, self.pool)
                checked = 0
                for stage in composition.stages:
                    if not any(n.op == 'matmul' and n.args[0].dtype.value == 'bf16'
                               for n in stage.kernel.nodes):
                        continue
                    self.assertEqual(stage.schedule.bf16_mode, 'strict')
                    source, _, metadata = self.compiler._source(stage.kernel, backend,
                                                                stage.schedule, TARGET)
                    self.assertIn('sme-f32f32', metadata['target']['features'])
                    self.assertNotIn('sme-b16f32', metadata['target']['features'])
                    self.assertIn('llvm.aarch64.sme.mopa.nxv4f32' if backend == 'llvm'
                                  else 'svmopa_za32_f32', source)
                    self.assertNotIn('mopa.wide.nxv8bf16', source)
                    self.assertNotIn('svmopa_za32_bf16', source)
                    checked += 1
                self.assertEqual(checked, 1)

    def test_consent_does_not_apply_without_bfloat_product(self):
        matrix = Schedule(matrix_engine='sme', bf16_mode='sme-standard')
        with self.assertRaisesRegex(ValueError, 'BF16 matrix product'):
            plan_composition(mixed_expression('f16'), compiler=self.compiler, target=TARGET,
                             matrix_schedule=matrix)
        vector = Schedule(matrix_engine='sve')
        config = TuningConfig(matrix, partition=ExpressionPartition(vector))
        with self.assertRaisesRegex(ValueError, 'numerical contracts'):
            replace(config, partition=ExpressionPartition(replace(vector, math_mode='fast')))

    def test_workspace_skips_and_missing_pool_preserve_original_plan(self):
        kernel = mixed_expression('f16')
        base = plan_schedules(kernel, compiler=self.compiler, target=TARGET)
        self.assertIs(_composition_alternatives(base, kernel, self.compiler, TARGET, None), base)
        plan = self.discover(kernel, workspace_limit=0)
        rows = [r for r in plan.report['candidates'] if 'partition' in r['configuration']]
        self.assertTrue(rows)
        self.assertTrue(all(r['status'] in ('workspace-skipped', 'unsupported') for r in rows))


if __name__ == '__main__':
    unittest.main()
