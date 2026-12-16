"""Launch-local metadata reuse must preserve every emitted stage byte."""

from dataclasses import replace
from copy import deepcopy
import hashlib
import json
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, Target, input_tensor
from aks.preparation_lowering import emit_preparation_stage
from aks.shared_launch import lower_shared, stage_source, stage_sources
from test_auto_schedule import TARGET, offline_compiler


def legacy_source(compiler, stage, plan, backend):
    target = Target(**plan.to_dict()['target'])
    _, flags, metadata = compiler._source(stage.program.kernel, backend, stage.program.schedule, target)
    source = emit_preparation_stage(stage, backend)
    metadata.pop('workspace_plan', None)
    metadata.pop('region_plan', None)
    # A shared stage uses the preparation plan, not standalone input demand.
    metadata.pop('workspace_demand', None)
    if 'block_plan' in metadata:
        metadata['origin_block_plan'] = metadata.pop('block_plan')
    metadata.update(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        workspace_bytes=stage.program.workspace_bytes,
        preparation_stage=dict(role=stage.role, task=stage.task, region=stage.region,
            **(dict(shard=stage.shard, shards=stage.shards) if stage.shards != 1 else {}),
            plan_sha256=hashlib.sha256(json.dumps(plan.to_dict(), sort_keys=True).encode()).hexdigest()))
    return source, flags, metadata


def fixture(dtype='f32', *, split=1):
    a, b = input_tensor('a', (65,19), dtype), input_tensor('b', (19,67), dtype)
    kernel = Kernel('stage_source_reuse', a @ b)
    schedule = Schedule(matrix_engine='sme', tile=(32,32,8), threads=4,
        task_shape=(32,32), shared_packing=True, pack_rhs=dtype == 'f32',
        za_pack=dtype != 'i8', preparation_splits=split, output_layout='strided',
        bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
    return kernel, schedule, lower_shared(kernel, schedule, TARGET)


class StageSourceReuseTests(unittest.TestCase):
    def test_shared_stages_exclude_standalone_workspace_demand(self):
        compiler = offline_compiler()
        _, _, stages = fixture(split=2)
        specs = stages.producers + stages.consumers
        for backend in ('llvm', 'c'):
            with self.subTest(backend=backend):
                first = specs[0]
                _, _, ordinary = compiler._source(
                    first.program.kernel, backend, first.program.schedule, TARGET)
                self.assertIn('workspace_demand', ordinary)
                records = list(stage_sources(compiler, specs, stages.plan, backend))
                for stage, (_, _, metadata) in zip(specs, records):
                    self.assertNotIn('workspace_demand', metadata)
                    self.assertNotIn('workspace_plan', metadata)
                    self.assertNotIn('region_plan', metadata)
                    self.assertNotIn('block_plan', metadata)
                    if stage.program.block_plan is not None:
                        self.assertEqual(metadata['origin_block_plan'],stage.program.block_plan)
                    self.assertEqual(metadata['workspace_bytes'], stage.program.workspace_bytes)
                    self.assertEqual(metadata['preparation_stage']['role'], stage.role)

    def test_compiler_free_bundle_inspector_preserves_metadata_contract(self):
        from aks.grid_composition_bundle import _PlanInspector
        from aks.runtime import Compiler

        compiler = offline_compiler()
        kernel, shared, _ = fixture()
        schedules = (Schedule(), replace(shared, shared_packing=False), shared)
        with patch.object(Compiler, '__init__', side_effect=AssertionError('toolchain discovery')), \
             patch('subprocess.run', side_effect=AssertionError('subprocess')):
            inspector = _PlanInspector(compiler.identity)
            for backend in ('c', 'llvm'):
                for schedule in schedules:
                    with self.subTest(backend=backend, schedule=schedule):
                        self.assertEqual(
                            inspector.inspect(kernel, backend=backend, schedule=schedule, target=TARGET),
                            compiler.inspect(kernel, backend=backend, schedule=schedule, target=TARGET))

    def test_sources_flags_and_metadata_match_uncached_path(self):
        compiler = offline_compiler()
        for dtype, split in (('f32',1), ('f32',2), ('i8',1), ('f16',1), ('bf16',1)):
            _, _, stages = fixture(dtype, split=split)
            specs = stages.producers + stages.consumers
            for backend in ('llvm','c'):
                with self.subTest(dtype=dtype, split=split, backend=backend):
                    expected = [legacy_source(compiler, s, stages.plan, backend) for s in specs]
                    actual = list(stage_sources(compiler, specs, stages.plan, backend))
                    self.assertEqual(actual, expected)
                    self.assertEqual(stage_source(compiler, specs[0], stages.plan, backend), expected[0])

    def test_no_ordinary_emission_and_one_metadata_record_per_kernel_schedule_role(self):
        compiler = offline_compiler()
        _, _, stages = fixture(split=2)
        specs = stages.producers + stages.consumers
        unique = {(s.program.kernel.digest, s.program.schedule, s.role) for s in specs}
        self.assertLess(len(unique), len(specs))
        with patch.object(compiler, '_source', side_effect=AssertionError('ordinary emission')), \
             patch.object(compiler, '_source_metadata', wraps=compiler._source_metadata) as metadata:
            list(stage_sources(compiler, specs, stages.plan, 'llvm'))
            self.assertEqual(metadata.call_count, len(unique))

    def test_strict_bfloat_roles_preserve_distinct_instruction_requirements(self):
        compiler = offline_compiler()
        a,b = input_tensor('a',(65,19),'bf16'),input_tensor('b',(19,67),'bf16')
        graph = Kernel('strict_stage_roles',a @ b)
        config = Schedule(matrix_engine='sme',tile=(32,32,8),threads=4,
                          task_shape=(32,32),shared_packing=True,output_layout='strided')
        stages = lower_shared(graph,config,TARGET)
        specs = stages.producers + stages.consumers
        self.assertTrue(stages.producers and stages.consumers)
        for backend in ('llvm','c'):
            records = list(stage_sources(compiler,specs,stages.plan,backend))
            for stage,(_,_,metadata) in zip(specs,records):
                features = metadata['target']['features']
                self.assertNotIn('sme-b16f32',features)
                self.assertEqual('sme-f32f32' in features,stage.role == 'compute')
                self.assertEqual(metadata['target']['sve_bits'],TARGET.sve_bits)

    def test_no_metadata_aliases_or_cross_call_cache(self):
        compiler = offline_compiler()
        _, _, stages = fixture()
        stage = stages.producers[0]
        expected = deepcopy(legacy_source(compiler, stage, stages.plan, 'c'))
        stream = stage_sources(compiler, (stage,stage), stages.plan, 'c')
        first = next(stream)
        first[1].append('changed')
        first[2]['kernel'].clear()
        first[2]['toolchain'].clear()
        self.assertEqual(next(stream), expected)
        compiler.identity['version'] += ' changed'
        fresh = list(stage_sources(compiler, (stage,), stages.plan, 'c'))[0]
        self.assertNotEqual(fresh[2]['toolchain'], expected[2]['toolchain'])
        self.assertEqual(fresh, legacy_source(compiler, stage, stages.plan, 'c'))

    def test_distinct_schedules_and_backends_are_not_conflated(self):
        compiler = offline_compiler()
        _, _, stages = fixture()
        stage = stages.producers[0]
        alternate = replace(stage, program=replace(stage.program,
                            schedule=replace(stage.program.schedule, output_layout='contiguous')))
        for backend in ('llvm','c'):
            expected = [legacy_source(compiler, s, stages.plan, backend) for s in (stage, alternate)]
            with patch.object(compiler, '_source_metadata', wraps=compiler._source_metadata) as metadata:
                self.assertEqual(list(stage_sources(compiler, (stage,alternate), stages.plan, backend)), expected)
                self.assertEqual(metadata.call_count, 2)

    def test_inspection_estimates_remain_identical(self):
        compiler = offline_compiler()
        kernel, schedule, _ = fixture(split=2)
        for backend in ('llvm','c'):
            actual = compiler.inspect(kernel, schedule=schedule, target=TARGET, backend=backend)
            with patch('aks.shared_launch.stage_sources', side_effect=lambda c, ss, p, b:
                       (legacy_source(c, s, p, b) for s in ss)):
                expected = compiler.inspect(kernel, schedule=schedule, target=TARGET, backend=backend)
            self.assertEqual(actual, expected)

    def test_ordinary_metadata_retains_original_graph_before_cse(self):
        compiler = offline_compiler()
        x = input_tensor('x', (19,))
        graph = Kernel('duplicate_graph', (x + 1) * (x + 1))
        for engine in ('scalar', 'sve'):
            for backend in ('llvm', 'c'):
                schedule = Schedule(matrix_engine=engine,
                                    tile=(4, 64, 1) if engine == 'sve' else (16, 32, 32))
                _, _, metadata = compiler._source(graph, backend, schedule, TARGET)
                self.assertEqual(metadata['kernel'], graph.to_dict(include_sources=False))

    def test_existing_stage_rejects_wrong_toolchain_and_backend(self):
        compiler = offline_compiler()
        _, _, stages = fixture()
        specs = stages.producers + stages.consumers
        with self.assertRaises(ValueError):
            list(stage_sources(compiler, specs, stages.plan, 'unknown'))
        compiler.identity['triple'] = 'x86_64-linux-gnu'
        with self.assertRaises(ValueError):
            list(stage_sources(compiler, specs, stages.plan, 'llvm'))


if __name__ == '__main__':
    unittest.main()
