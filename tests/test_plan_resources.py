"""Offline planning uses the same resource contract as ordinary source JIT."""

from contextlib import ExitStack
import json
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import ExecutionResources, Kernel, Schedule, Target, input_tensor, jit
from aks.resources import compilation_resources, current_resources
from aks.runtime import Compiler
from test_auto_schedule import TARGET, offline_compiler
from test_jit_composition import mlp, samples, expected_mlp, check_outputs


def matrix(left, right):
    return left @ right


def vector(values):
    return values * 2 + 1


def source_hashes(report):
    if report.get('kind') == 'choice':
        return source_hashes(report['branches'][report['fallback']])
    if 'source_sha256' in report:
        return {report['source_sha256']}
    if 'stages' in report:
        children = report['stages']
    else:
        children = report['children']
        children = children.values() if isinstance(children, dict) else children
    result = set().union(*(source_hashes(child) for child in children))
    if 'producers' in report:
        result |= source_hashes(report['producers'])
    return result


class PlanResourcesTests(unittest.TestCase):
    def setUp(self):
        self.compiler = offline_compiler()
        self.kernel = Kernel('resource_plan', input_tensor('values', (7, 33)) + 1)

    def offline(self):
        stack = ExitStack()
        for name in ('aks.target.Target.host', 'aks.topology.CpuTopology.host',
                     'aks.cache_locality._private_l2_for_affinity', 'subprocess.run'):
            stack.enter_context(patch(name, side_effect=AssertionError('planning queried host or built code')))
        return stack

    def test_resources_are_authoritative_and_reports_detached(self):
        resources = ExecutionResources(TARGET, 2, 262144)
        outer = ExecutionResources(TARGET, 4, 786432)
        with self.offline(), compilation_resources(outer):
            first = self.compiler.plan(self.kernel, resources=resources)
            self.assertIs(current_resources(), outer)
            second = self.compiler.plan(self.kernel, resources=resources, target=TARGET, workers=2)
            self.assertEqual(first, second)
            self.assertEqual(first['execution_resources'], resources.to_dict())
            first['execution_resources']['cache_bytes'] = 1
            self.assertEqual(second['execution_resources']['cache_bytes'], 262144)
        self.assertIsNone(current_resources())
        json.dumps(second, allow_nan=False)

    def test_incompatible_contract_is_rejected_before_lowering(self):
        resources = ExecutionResources(TARGET, 2, 262144)
        for options, error in (({'resources': object()}, TypeError),
                               ({'target': Target('other')}, ValueError),
                               ({'workers': 1}, ValueError),
                               ({'workers': True}, ValueError),
                               ({'schedule': Schedule(threads=3)}, ValueError)):
            with self.subTest(options=options), self.offline(), \
                 patch.object(self.compiler, '_source', side_effect=AssertionError('invalid contract lowered')):
                with self.assertRaises(error):
                    self.compiler.plan(self.kernel, **dict({'resources': resources}, **options))

    def test_legacy_defaults_and_lifetime_analysis_keep_sources(self):
        with self.offline():
            for backend in ('c', 'llvm'):
                legacy = self.compiler.plan(self.kernel, target=TARGET, backend=backend)
                explicit = self.compiler.plan(self.kernel, resources=ExecutionResources(TARGET, 1),
                                              backend=backend)
                self.assertNotIn('execution_resources', legacy)
                explicit.pop('execution_resources')
                self.assertEqual(legacy, explicit)
                explained = self.compiler.plan(self.kernel, resources=ExecutionResources(TARGET, 1),
                    backend=backend, register_lifetimes=True)
                self.assertEqual(explained['source_sha256'], legacy['source_sha256'])
                self.assertIn('register_pressure', explained)
            with patch.object(self.compiler, '_source', side_effect=RuntimeError('lowering failure')):
                with self.assertRaisesRegex(RuntimeError, 'lowering failure'):
                    self.compiler.plan(self.kernel, resources=ExecutionResources(TARGET, 1))
        self.assertIsNone(current_resources())

    def test_private_cache_changes_real_half_matrix_plan(self):
        kernel = Kernel('cache_plan', input_tensor('left', (512, 256), 'f16') @
                        input_tensor('right', (256, 512), 'f16'))
        with self.offline():
            for backend in ('c', 'llvm'):
                unknown = self.compiler.plan(kernel, resources=ExecutionResources(TARGET, 1), backend=backend)
                known = self.compiler.plan(kernel, resources=ExecutionResources(TARGET, 1, 262144),
                                           backend=backend)
                self.assertFalse(unknown['schedule'].get('tile_group'))
                self.assertTrue(known['schedule']['tile_group'])
                self.assertNotEqual(known['source_sha256'], unknown['source_sha256'])

    def test_private_cache_changes_fp32_grid_without_compilation(self):
        kernel = Kernel('cache_grid', input_tensor('left', (256, 512)) @
                        input_tensor('right', (512, 512)))
        with self.offline():
            for backend in ('c', 'llvm'):
                unknown = self.compiler.plan(kernel, resources=ExecutionResources(TARGET, 1), backend=backend)
                known = self.compiler.plan(kernel, resources=ExecutionResources(TARGET, 1, 262144),
                                           backend=backend)
                self.assertNotEqual(known['schedule']['tile'], unknown['schedule']['tile'])
                self.assertNotEqual(known['source_sha256'], unknown['source_sha256'])


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled Arm required')
class NativePlanResourcesTests(unittest.TestCase):
    def test_normal_jit_and_unloaded_artifacts_match_resource_plan(self):
        compiler = Compiler()
        target = Target.host()
        rng = np.random.default_rng(20261117)
        cases = [(vector, (rng.normal(size=(7, 33)).astype('f4'),), 1, None),
                 (mlp, samples(), 1, 262144)]
        for dtype, shape, workers, cache in (
                ('f16', (512, 512, 256), 1, None),
                ('f16', (512, 512, 256), 1, 262144),
                ('f32', (256, 512, 512), 1, 262144),
                ('f32', (129, 97, 65), 2, 786432),
                ('i8', (129, 97, 65), 2, 786432)):
            rows, columns, reduction = shape
            numpy_dtype = {'f16': 'f2', 'f32': 'f4', 'i8': 'i1'}[dtype]
            arrays = tuple(rng.integers(-2, 3, size).astype(numpy_dtype)
                           for size in ((rows, reduction), (reduction, columns)))
            cases.append((matrix, arrays, workers, cache))
        for backend in ('c', 'llvm'):
            for function, arrays, workers, cache in cases:
                with self.subTest(backend=backend, function=function.__name__, workers=workers,
                                  dtype=str(arrays[0].dtype), cache=cache):
                    resources = ExecutionResources(target, workers, cache)
                    with jit(function, compiler=compiler, resources=resources, backend=backend) as entry:
                        compiled = entry.compile(*arrays)
                        with patch.object(compiler, '_build_artifact', side_effect=AssertionError('plan built')), \
                             patch.object(Target, 'host', side_effect=AssertionError('plan queried host')):
                            planned = compiler.plan(compiled.kernel, resources=resources, backend=backend)
                        saved = compiled.explain()
                        while saved['kind'] == 'choice':
                            saved = saved['branches'][saved['fallback']]
                        self.assertEqual(source_hashes(planned), source_hashes(saved))
                        self.assertEqual(planned['workspace_bytes'], saved['workspace_bytes'])
                        if 'schedule' in planned:
                            self.assertEqual(planned['schedule'], saved['schedule'])
                            if planned.get('kind') == 'parallel':
                                self.assertEqual(planned['partition'], saved['partition'])
                                if 'shared_preparation' in planned:
                                    self.assertEqual(planned['shared_preparation'], saved['shared_preparation'])
                                else:
                                    self.assertEqual(planned['workspace_offsets'], saved['workspace_offsets'])
                        else:
                            self.assertEqual(planned['dependencies'], saved['dependencies'])
                            self.assertEqual(planned['scratch_offsets'], saved['scratch_offsets'])
                            self.assertEqual(json.dumps(planned['stage_bindings']),
                                             json.dumps(saved['stage_bindings']))
                        result = compiled(*arrays)
                        if function is mlp:
                            check_outputs(result, expected_mlp(*arrays))
                        else:
                            expected = (arrays[0] * 2 + 1 if function is vector else
                                        arrays[0].astype('f8') @ arrays[1].astype('f8'))
                            np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)
                    with jit(function, compiler=compiler, resources=resources, backend=backend) as entry:
                        artifact = entry.compile_artifact(*arrays)
                        self.assertEqual(source_hashes(artifact.explain()), source_hashes(planned))
                    print('PLAN_RESOURCE_PARITY_PASS', backend, function.__name__, workers,
                          str(arrays[0].dtype), cache, flush=True)
