"""Block planning must change executable schedules without changing dependencies."""
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
import numpy as np

from aks import BlockPolicy, Kernel, Schedule, input_tensor
from aks.block_ir import build, walk
from aks.block_planner import plan
from test_auto_schedule import TARGET, offline_compiler
from test_region_sme import block_graph, recurrence_graph


class BlockDataflowTests(unittest.TestCase):
    def test_policy_roundtrip(self):
        policy = BlockPolicy(reuse='local', pipeline=2)
        schedule = Schedule(matrix_engine='sme', _block_policy=policy, _block_automatic=True)
        self.assertEqual(Schedule(**schedule.to_dict()), schedule)
        self.assertEqual(schedule.child_schedule()._block_policy, policy)
        self.assertTrue(schedule.child_schedule()._block_automatic)
        for depth in (0, 5, True, 'unknown'):
            with self.assertRaises(ValueError):
                BlockPolicy(pipeline=depth)

    def test_while_condition_has_no_loop_carried_output(self):
        graph = build(recurrence_graph('while'))
        conditions = [r for r in walk(graph) if r.kind == 'condition']
        bodies = [r for r in walk(graph) if r.kind == 'while_result']
        self.assertTrue(conditions)
        self.assertTrue(bodies)
        self.assertTrue(all(not r.carried for r in conditions))
        self.assertTrue(all(r.carried for r in bodies))

    def test_distinct_matrix_shapes_receive_distinct_tiles(self):
        a, b = input_tensor('a', (16, 128), 'bf16'), input_tensor('b', (128, 64), 'bf16')
        c, d = input_tensor('c', (64, 128), 'bf16'), input_tensor('d', (128, 16), 'bf16')
        graph = Kernel('two_products', (a @ b, c @ d))
        schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard')
        result = plan(graph, schedule, TARGET, orient=False)
        choices = result.regions[0].matrices
        self.assertEqual(len(choices), 2)
        self.assertNotEqual(choices[0].tile, choices[1].tile)
        for choice in choices:
            self.assertLessEqual(choice.za_bytes, result.resources.za_bytes)
            self.assertLessEqual(choice.operand_vectors, result.resources.vector_registers - 12)

    def test_effect_order_and_topological_order(self):
        graph = block_graph()
        result = plan(graph, Schedule(matrix_engine='sme'), TARGET)
        for region in result.regions:
            positions = {v: i for i, v in enumerate(region.order)}
            for value in region.region.values:
                for parent in value.inputs:
                    self.assertLess(positions[parent], positions[value.identity])
            effects = [v.identity for v in region.region.values if v.effect not in {'pure', 'token'}]
            self.assertEqual(sorted(effects, key=positions.get), effects)

    def test_alias_extends_backing_lifetime(self):
        x = input_tensor('x', (8, 8))
        backing = x + 1
        alias = backing.T
        graph = Kernel('aliases', (alias + 2, backing + 3))
        region = plan(graph, Schedule(), TARGET, orient=False).regions[0]
        ids = {v.node: v.identity for v in region.region.values}
        self.assertGreaterEqual(region.lifetimes[ids[backing]].last, region.lifetimes[ids[alias]].last)

    def test_real_lowering_and_both_emitters(self):
        compiler = offline_compiler()
        for graph in (block_graph(), recurrence_graph('while'), recurrence_graph('conditional')):
            for bits in (128, 512):
                target = replace(TARGET, sme_bits=bits)
                schedule = Schedule(matrix_engine='sme', tile=(bits // 32, bits // 16, 32),
                    workspace_reuse=True, state_rotation=True, _block_policy=BlockPolicy(),
                    _block_automatic=True)
                for backend in ('c', 'llvm'):
                    source, _, metadata = compiler._source(graph, backend, schedule, target)
                    block = metadata['block_plan']
                    self.assertEqual(json.loads(json.dumps(metadata)), metadata)
                    self.assertTrue(block['automatic'])
                    self.assertTrue(block['lowered_regions'])
                    self.assertEqual(block['workspace_bytes'], metadata['workspace_bytes'])
                    self.assertIn('mopa', source.lower())
                    if backend == 'llvm':
                        from llvmlite import binding
                        binding.parse_assembly(source).verify()

    def test_public_plan_reports_executed_regions(self):
        report = offline_compiler().plan(block_graph(), target=TARGET, policy=BlockPolicy(pipeline=1))
        self.assertEqual(report['policy']['pipeline'], 1)
        self.assertTrue(report['lowered_regions']['regions'])

    def test_public_policy_preserves_explicit_geometry(self):
        from aks.jit import _plan_source
        compiler = offline_compiler()
        graph = block_graph()
        expert = Schedule(matrix_engine='sme', tile=(16, 16, 16))
        selected, composition = _plan_source(graph, compiler, TARGET, 'llvm', expert,
            allow_host_queries=False, policy=BlockPolicy(reuse='local', pipeline=1))
        self.assertIsNone(composition)
        self.assertFalse(selected._block_automatic)
        _, _, metadata = compiler._source(graph, 'llvm', selected, TARGET)
        self.assertFalse(metadata['block_plan']['automatic'])
        matrices = metadata['block_plan']['lowered_regions']['matrices']
        self.assertTrue(matrices)
        self.assertTrue(all(tuple(m['tile']) == expert.tile for m in matrices))

    def test_composition_inherits_policy_and_reinspects(self):
        from aks.jit import _plan_source
        compiler = offline_compiler()
        x, a = input_tensor('x', (17, 32)), input_tensor('a', (32, 48))
        b = input_tensor('b', (48, 19))
        graph = Kernel('policy_composition', (x @ a).relu() @ b)
        policy = BlockPolicy(reuse='local', pipeline=1)
        _, composition = _plan_source(graph, compiler, TARGET, 'llvm', None,
            allow_host_queries=False, policy=policy)
        self.assertIsNotNone(composition)
        schedules = tuple(stage.schedule for stage in composition.stages)
        self.assertTrue(all(s._block_policy == policy for s in schedules))
        self.assertEqual(composition.estimate, compiler.inspect_group(composition.group,
            schedules=schedules, backend='llvm', target=TARGET, workers=composition.estimate.workers))

    def test_shared_cache_budget_counts_outside_affinity(self):
        from aks.block_resources import cache_domains, working_set_fits
        from aks.topology import CpuCache
        cache = CpuCache(2, 'Unified', (0, 1, 2, 3), 4 << 20, 64, 2048, 16, 2)
        domain, = cache_domains((0, 1), (cache,))
        self.assertEqual(domain.per_worker, 1 << 20)
        self.assertTrue(working_set_fits(256 << 10, 256 << 10, domain.per_worker))
        self.assertFalse(working_set_fits(512 << 10, 512 << 10, domain.per_worker))
        self.assertEqual(cache_domains((9,), (cache,)), ())


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 execution required')
class NativeBlockDataflowTests(unittest.TestCase):
    def test_planned_loop_memory_and_export(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'block-dataflow'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(9021)
        for backend in ('c', 'llvm'):
            for reuse in ('auto', 'local', 'none'):
                graph = block_graph(19)
                schedule = Schedule(matrix_engine='sme', _block_policy=BlockPolicy(reuse=reuse, pipeline=2),
                                    _block_automatic=True)
                executable = compiler.build(graph, backend=backend, schedule=schedule)
                bundle = root / (backend + '-' + reuse)
                export_bundle(executable, bundle)
                loaded = OperatorBundle(bundle).load()
                a, b = rng.normal(size=(13, 19)).astype('f4'), rng.normal(size=(19, 29)).astype('f4')
                initial = rng.normal(size=(16, 32)).astype('f4')
                for count in (0, 1, 3):
                    wanted = initial.copy()
                    stop = min(count * 8, 19)
                    wanted[:13, :29] += a[:, :stop] @ b[:stop]
                    for entry in (executable, loaded):
                        destination = np.zeros((13, 29), 'f4')
                        call = entry.prepare(a=a, b=b, destination=destination, initial=initial,
                                             count=np.array(count, 'i4'))
                        actual, = call()
                        np.testing.assert_allclose(actual, wanted, rtol=3e-5, atol=3e-5)
                        np.testing.assert_allclose(destination, wanted[:13, :29], rtol=3e-5, atol=3e-5)


if __name__ == '__main__':
    unittest.main()
