"""Whole-composition equivalence preserves topology, placement and preparation."""
from copy import deepcopy
from dataclasses import replace
import hashlib
from itertools import count
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import (ConfirmationPolicy, Kernel, Schedule, TuningConfig, TuningDatabase,
                 input_tensor, load_tuning_report, restore_tuning, tune, tune_cached)
from aks.composition import ExpressionPartition
from aks.tuning import _build_candidate, _candidate_binaries, _json, _validate_report
from aks.tuning_equivalence import execution_identity
from aks.tuning_resources import PreflightPolicy
from test_auto_schedule import TARGET
from test_composition import samples
import test_group


def fixture(backend='llvm', threads=1, preparation=False, scratch=False):
    a, b = input_tensor('a', (9, 5)), input_tensor('b', (5, 7))
    product = a @ b
    value = ((product * 2 + 1) @ input_tensor('c', (7, 7))) if preparation else product
    kernel = Kernel('composition_equivalent', value * 2 + 1)
    cuts = tuple(i for i,n in enumerate(kernel.nodes) if n.op == 'matmul')
    matrix = Schedule(matrix_engine='sme', threads=threads, output_layout='strided')
    configs = tuple(TuningConfig(matrix, backend, ExpressionPartition(
        Schedule(matrix_engine='sve', tile=(1, 16, 1), threads=threads,
                 output_layout='strided', vector_loop=mode), cuts,
        reuse_preparations=preparation, _reuse_scratch=scratch)) for mode in ('split', 'split-full'))
    return kernel, configs


class CompositionEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.fixture = f = test_group.GroupTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.compiler, self.pool = f.compiler, f.pool
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.kernel, self.configs = fixture()
        self.arrays = samples(self.kernel)
        self.hashes = {}
        original = self.compiler.build

        def build(kernel, **options):
            child = original(kernel, **options)
            if options['schedule'].threads == 1:
                source, flags, metadata = self.compiler._source(kernel, options['backend'],
                    options['schedule'], options['target'])
                child.library = Path(self.temp.name)/(str(len(self.hashes))+'.so')
                child.metadata = {'metadata':metadata}
                self.hashes[str(child.library)] = hashlib.sha256(source.encode()).hexdigest()
            return child
        self.compiler.build = build
        for context in (patch('aks.tuning.file_hash', side_effect=lambda p:self.hashes.get(str(p), '0'*64)),
                        patch('aks.tuning.Target.host', return_value=TARGET),
                        patch('aks.tuning.time.perf_counter_ns', side_effect=count(1, 1000))):
            context.start()
            self.addCleanup(context.stop)
        self.options = dict(compiler=self.compiler, target=TARGET, pool=self.pool,
            reference=self.kernel.interpret(**self.arrays), rtol=1e-5, atol=1e-6,
            environment={'scope':'synthetic-composition-correctness'}, rounds=2,
            repetitions=2, warmups=0, parallel_entry='python', preflight=PreflightPolicy())

    def run_tune(self, **options):
        return tune(self.kernel, self.arrays, self.configs, **dict(self.options, **options))

    def test_prunes_before_binding_and_counts_workspace_once(self):
        from aks.composition import CompiledComposition
        prepares = []
        original = CompiledComposition.prepare
        def prepare(executable, **kwargs):
            prepares.append(executable)
            return original(executable, **kwargs)
        with patch.object(CompiledComposition, 'prepare', prepare):
            result = self.run_tune()
        self.assertEqual(len(prepares), 1)
        rows = result.report['candidates']
        self.assertEqual([r['status'] for r in rows], ['measured', 'binary-equivalent'])
        self.assertEqual(rows[1]['samples_ns'], [])
        self.assertEqual(rows[0]['execution_identity'], rows[1]['execution_identity'])
        self.assertEqual(len(rows[0]['execution_identity']['stages']), 2)
        self.assertEqual(result.report['retained_workspace_bytes'], result.executable.workspace_bytes)
        _validate_report(result.report)
        for a in self.arrays.values(): a[...] *= .5
        np.testing.assert_allclose(result.call()[0], self.kernel.interpret(**self.arrays)[0], rtol=1e-5)

    def test_reference_first_save_restore_and_cached_replay(self):
        database = TuningDatabase(Path(self.temp.name)/'policy.sqlite3')
        result = tune_cached(self.kernel, self.arrays, self.configs, database=database,
                            **dict(self.options, policy=ConfirmationPolicy(1)))
        self.assertEqual([r['status'] for r in result.report['candidates']], ['binary-equivalent', 'measured'])
        path = Path(self.temp.name)/'report.json'
        result.save(path)
        self.assertEqual(load_tuning_report(path), result.report)
        with patch('aks.tuning.time.perf_counter_ns', side_effect=AssertionError('retimed')):
            hit = tune_cached(self.kernel, self.arrays, self.configs, database=database,
                              **dict(self.options, policy=ConfirmationPolicy(1)))
        self.assertTrue(hit.reused)

    def test_wiring_layout_dependency_and_library_changes_remain_distinct(self):
        config = self.configs[0]
        exe = _build_candidate(config, self.compiler, self.kernel, TARGET, self.pool, self.arrays)
        def identity(value, candidate=config):
            children = _candidate_binaries(candidate, value)
            binaries = [dict(path=str(c.library), sha256=self.hashes[str(c.library)]) for c in children]
            return execution_identity(candidate, value, binaries)
        first = identity(exe)
        plan = exe.plan
        variants = [replace(plan, dependencies=((0, 1),)), replace(plan, column_major=(plan.intermediate_ids[0],)),
                    replace(plan, _reuse_scratch=True),
                    replace(plan, stages=tuple(reversed(plan.stages))),
                    replace(plan, stages=(replace(plan.stages[0], outputs=(plan.output_ids[0],)), *plan.stages[1:]))]
        for altered in variants:
            with self.subTest(plan=altered):
                self.assertNotEqual(first, identity(replace(exe, plan=altered)))
        self.hashes[str(exe.executable.children[0].library)] = 'e'*64
        self.assertNotEqual(first, identity(exe))
        changed = replace(config, partition=replace(config.partition, _reuse_scratch=True))
        self.assertNotEqual(first, identity(exe, changed))

    def test_rehashed_corrupt_composition_reports_fail(self):
        result = self.run_tune()
        for field in ('stages', 'dependencies', 'scratch_layout', 'preparation', 'libraries'):
            report = result.report
            identity = report['candidates'][1]['execution_identity']
            identity.pop(field)
            with self.subTest(field=field), self.assertRaises((ValueError, KeyError)):
                _validate_report(report)

    def test_custom_children_and_framework_entries_keep_measurements(self):
        from aks.runtime import Executable
        config = self.configs[0]
        exe = _build_candidate(config, self.compiler, self.kernel, TARGET, self.pool, self.arrays)
        class Custom(Executable): pass
        child = object.__new__(Custom)
        object.__setattr__(exe.executable, 'children', (child, *exe.executable.children[1:]))
        self.assertIsNone(execution_identity(config, exe, []))
        entry = SimpleNamespace(wrap=lambda config, executable, call:call,
                                check=lambda:None, restore=lambda state:None,
                                reset=lambda state, outputs, refs:None)
        result = self.run_tune(_entry=entry)
        self.assertEqual([r['status'] for r in result.report['candidates']], ['measured']*2)

    def test_preparation_contract_and_order_are_not_discarded(self):
        from aks.composition_preparation import (_CompiledPreparation,
            _inspect_composition_preparations, _preparation_sources)
        from aks.shared_launch import _StageBinary
        kernel, configs = fixture(preparation=True)
        config = replace(configs[0], partition=replace(configs[0].partition, reuse_preparations=False))
        arrays = {k:np.asfortranarray(v) for k,v in samples(kernel).items()}
        exe = _build_candidate(config, self.compiler, kernel, TARGET, self.pool, arrays)
        preflight = _inspect_composition_preparations(exe.plan, arrays,
            hoist_single=True, compiler=self.compiler)
        stages = []
        for node, spec, source, metadata in _preparation_sources(preflight, exe.plan, self.compiler):
            binary = object.__new__(_StageBinary)
            binary.library = Path(self.temp.name)/(str(len(self.hashes))+'-stage.so')
            binary.metadata = {'metadata':metadata}
            self.hashes[str(binary.library)] = hashlib.sha256(source.encode()).hexdigest()
            stages.append((node, spec.task, binary))
        self.assertTrue(stages)
        preparation = _CompiledPreparation(exe.plan, preflight, tuple(stages))
        config = replace(config, partition=replace(config.partition, reuse_preparations=True))
        def identity(prepared):
            value = replace(exe, _preparation=prepared)
            binaries = [dict(path=str(c.library), sha256=self.hashes[str(c.library)])
                        for c in _candidate_binaries(config, value)]
            return execution_identity(config, value, binaries)
        first = identity(preparation)
        changed = replace(preparation, preflight=replace(preflight,
            retained_workspace_bytes=preflight.retained_workspace_bytes+64))
        self.assertNotEqual(first, identity(changed))
        node, task, binary = stages[0]
        self.assertNotEqual(first, identity(replace(preparation,
            stages=((node, task+1, binary), *stages[1:]))))
        self.hashes[str(binary.library)] = 'f'*64
        self.assertNotEqual(first, identity(preparation))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeCompositionEquivalenceTests(unittest.TestCase):
    @patch('aks.tuning.time.perf_counter_ns', side_effect=count(1, 1000))
    def test_dual_backend_serial_parallel_preparation_and_replay(self, clock):
        from aks import ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'composition-equivalence'
        root.mkdir(parents=True, exist_ok=True)
        compiler = Compiler(cache_dir=root/'cache')
        records = []
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for backend in ('c', 'llvm'):
                for threads, preparation, scratch in ((1, False, False), (2, False, False),
                                                       (1, True, False), (1, False, True)):
                    kernel, configs = fixture(backend, threads, preparation, scratch)
                    arrays = {k:np.asfortranarray(v) for k,v in samples(kernel).items()}
                    arrays['a'] = arrays['a'][:, ::-1]
                    def reference():
                        value = arrays['a'].astype('f8') @ arrays['b'].astype('f8')
                        if preparation:
                            value = (value*2+1) @ arrays['c'].astype('f8')
                        return (value*2+1,)
                    options = dict(compiler=compiler, pool=pool, target=pool.target,
                        reference=reference(), rtol=3e-5, atol=3e-6, preflight=PreflightPolicy(),
                        environment={'scope':'composition-equivalence-correctness'}, rounds=3,
                        warmups=1, repetitions=2, policy=ConfirmationPolicy(1))
                    result = tune(kernel, arrays, configs, **options)
                    rows = result.report['candidates']
                    self.assertEqual([r['status'] for r in rows], ['binary-equivalent', 'measured'])
                    self.assertEqual(rows[0]['execution_identity'], rows[1]['execution_identity'])
                    name = f'{backend}-{threads}-{int(preparation)}-{int(scratch)}'
                    path = root/(name+'.json')
                    result.save(path)
                    self.assertEqual(load_tuning_report(path), result.report)
                    for a in arrays.values(): a[...] *= .5
                    restore_options = {k:v for k,v in options.items() if k not in
                                       ('rounds', 'warmups', 'repetitions', 'policy', 'preflight')}
                    restore_options['reference'] = reference()
                    with patch('aks.tuning.time.perf_counter_ns', side_effect=AssertionError('retimed restore')):
                        restored = restore_tuning(path, kernel, arrays, configs, **restore_options)
                    np.testing.assert_allclose(restored.call()[0], reference()[0], rtol=3e-5, atol=3e-6)
                    public = dict(arrays, output=restored.call.outputs[0])
                    export_program(restored.call.graph, root/(name+'-bundle'), bindings=public)
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('bundle compiled')):
                        with ProgramBundle(root/(name+'-bundle')).prepare(public, pool=pool) as reloaded:
                            arrays['a'] *= .75
                            reloaded()
                            np.testing.assert_allclose(public['output'], reference()[0], rtol=3e-5, atol=3e-6)
                    records.append(dict(name=name, statuses=[r['status'] for r in rows],
                        workspace_bytes=[r['workspace_bytes'] for r in rows],
                        retained_workspace_bytes=result.report['retained_workspace_bytes'],
                        order=result.report['order'], identity=rows[1]['execution_identity']))
                    print('COMPOSITION_EQUIVALENCE_CASE', name, flush=True)
        (root/'report.json').write_text(json.dumps(dict(status='passed', records=records,
            timing='synthetic-correctness-clock-no-runtime-performance-claim'), indent=2)+'\n')
