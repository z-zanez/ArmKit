"""Group search pruning: callbacks test logic, scheduled runs test real artifacts."""

from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (ConfirmationPolicy, GroupScheduleConfig, Kernel, KernelGroup,
                 Schedule, input_tensor, tune_group)
from aks.group_equivalence import group_execution_identity
from aks.group_policy import validate_group_report
from aks.group_tuning import _binaries
import test_group_tuning


def native_fixture(backend, threads, inplace):
    x = input_tensor('x', (9, 7))
    a = input_tensor('a', (17, 33), 'i8')
    b = input_tensor('b', (33, 19), 'i8')
    group = KernelGroup('equivalent_group', (Kernel('increment', x+1), Kernel('integer', a@b)))
    base = (Schedule(matrix_engine='sve', tile=(1, 16, 1), output_layout='strided',
                     threads=threads, task_policy='static' if threads > 1 else 'dynamic'),
            Schedule(matrix_engine='sme', threads=threads, task_policy='static' if threads > 1 else 'dynamic',
                     task_rows=16 if threads > 1 else 0, shared_packing=threads > 1))
    configs = tuple(GroupScheduleConfig((replace(base[0], vector_loop=mode), base[1]), backend, 'ready')
                    for mode in ('split', 'split-full'))
    data = np.arange(63, dtype='f4').reshape(9, 7)[:, ::-1]
    rng = np.random.default_rng(197)
    arrays = (dict(x=data), dict(a=rng.integers(-4, 5, (17, 33), dtype='i1')[:, ::-1],
                               b=rng.integers(-4, 5, (33, 19), dtype='i1')))
    outputs = ((data if inplace else np.full_like(data, -71),), (np.full((17, 19), -99, 'i4'),))
    product = arrays[1]['a'].astype('i4') @ arrays[1]['b'].astype('i4')
    references = {count: ((data.copy()+(count if inplace else 1),), (product,)) for count in (1, 3)}
    return group, configs, arrays, outputs, references


class GroupEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.f = test_group_tuning.GroupTuningTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.configs = tuple(GroupScheduleConfig((Schedule(matrix_engine='sve', tile=(1,16,1), vector_loop=mode),)*2, 'llvm', 'static')
                             for mode in ('split', 'split-full'))

    def test_prunes_before_preparation_and_protects_reference(self):
        from aks.group import GroupedExecutable
        original = GroupedExecutable.prepare
        prepared = []
        def prepare(exe, *args, **kwargs):
            prepared.append(exe)
            return original(exe, *args, **kwargs)
        with patch.object(GroupedExecutable, 'prepare', prepare):
            result = self.f.search(configurations=self.configs, policy=ConfirmationPolicy(1))
        self.assertEqual(len(prepared), 1)
        self.assertEqual([r['status'] for r in result.report['candidates']], ['binary-equivalent', 'measured'])
        self.assertEqual(result.report['order'], [[1]]*4)
        self.assertEqual(result.report['selected'], 1)
        self.assertEqual(result.report['candidates'][0]['equivalent_to'], 1)
        validate_group_report(result.report)
        self.assertFalse(self.f.fixture.errors)

    def test_policy_and_metadata_changes_stay_distinct(self):
        result = self.f.search(configurations=(self.configs[0], replace(self.configs[1], policy='dynamic')))
        self.assertTrue(all(row['status']=='measured' for row in result.report['candidates']))
        original = self.f.compiler.build
        def changed(*args, **kwargs):
            exe = original(*args, **kwargs)
            exe.metadata['metadata']['flags'] = ['-O3' if kwargs['schedule'].vector_loop=='split' else '-O2']
            return exe
        with patch.object(self.f.compiler, 'build', changed):
            result = self.f.search(configurations=self.configs)
        self.assertTrue(all(row['status']=='measured' for row in result.report['candidates']))
        validate_group_report(result.report)

    def test_corrupt_evidence_rejected_and_old_reports_supported(self):
        result = self.f.search(configurations=self.configs)
        for mutation in ('missing', 'self', 'hash', 'workspace', 'policy', 'samples', 'child', 'order'):
            report = result.report
            row = report['candidates'][1]
            if mutation=='missing': row.pop('execution_identity')
            elif mutation=='self': row['equivalent_to']=1
            elif mutation=='hash': row['binaries'][0]['sha256']='0'*64
            elif mutation=='workspace': row['execution_identity']['workspace_offsets'][0]=64
            elif mutation=='policy': row['execution_identity']['policy']='ready'
            elif mutation=='samples': row['samples_ns']=[1]
            elif mutation=='child': row['execution_identity']['members'].pop()
            else: row['execution_identity']['members'][0]['kind']='parallel'
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_group_report(report)
        legacy = self.f.search().report
        for row in legacy['candidates']: row.pop('execution_identity', None)
        validate_group_report(legacy)

    def test_unknown_group_subclass_is_not_pruned(self):
        from aks.group import GroupedExecutable
        class CustomGroup(GroupedExecutable): pass
        original = self.f.compiler.build_group
        def build(*args, **kwargs):
            exe = original(*args, **kwargs)
            return CustomGroup(exe.group, exe.children, exe.schedules, exe.pool, exe.estimate)
        with patch.object(self.f.compiler, 'build_group', build):
            result = self.f.search(configurations=self.configs)
        self.assertTrue(all(row['status']=='measured' for row in result.report['candidates']))
        self.assertTrue(all('execution_identity' not in row for row in result.report['candidates']))

    def test_real_sources_match_and_worker_contracts_remain_distinct(self):
        from test_auto_schedule import TARGET, offline_compiler
        compiler = offline_compiler()
        for backend in ('c', 'llvm'):
            for threads in (1, 2):
                group, configs, *_ = native_fixture(backend, threads, False)
                estimates = [compiler.inspect_group(group, schedules=c.schedules, backend=backend,
                                                   target=TARGET, workers=2) for c in configs]
                self.assertEqual(estimates[0], estimates[1])
        exe = self.f.compiler.build_group(self.f.group, schedules=self.configs[0].schedules,
                                         pool=self.f.pool)
        first = group_execution_identity(self.configs[0], exe, _binaries(exe))
        object.__setattr__(exe, 'estimate', replace(exe.estimate, workers=1))
        self.assertNotEqual(first, group_execution_identity(self.configs[0], exe, _binaries(exe)))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled native group search required')
class NativeGroupEquivalenceTests(unittest.TestCase):
    def test_both_backends_serial_parallel_replay_cache_and_export(self):
        from aks import (CpuTopology, GroupTuningDatabase, ProgramBundle, export_program,
                         tune_group_cached)
        from aks.group import GroupedExecutable
        from aks.pool import NativePool
        from aks.runtime import Compiler, file_hash
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'group-equivalence'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root/'kernels')
            records = []
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for backend in ('c', 'llvm'):
                    for threads in (1, 2):
                        for inplace in (False, True):
                            name = f'{backend}-{threads}-{int(inplace)}'
                            group, configs, arrays, outputs, refs = native_fixture(backend, threads, inplace)
                            original = tuple(tuple(a.copy() for a in row) for row in outputs)
                            options = dict(compiler=compiler, pool=pool, outputs=outputs, reference=refs,
                                rtol=0, atol=0, rounds=2, repetitions=3, warmups=0,
                                policy=ConfirmationPolicy(1),
                                environment={'memory':'default allocator; group-equivalence validation'})
                            db = GroupTuningDatabase(root/(name+'.sqlite'))
                            with patch.object(GroupedExecutable, 'prepare', autospec=True,
                                              side_effect=GroupedExecutable.prepare) as prepare:
                                result = tune_group_cached(group, arrays, configs, database=db, **options)
                                self.assertEqual(prepare.call_count, 1)
                            report = result.report
                            validate_group_report(report)
                            self.assertEqual([r['status'] for r in report['candidates']], ['binary-equivalent','measured'])
                            self.assertEqual(report['order'], [[1]]*2)
                            self.assertEqual(report['selected'], 1)
                            for out, old in zip(outputs, original):
                                for a, b in zip(out, old): np.testing.assert_array_equal(a,b)
                            result.save(root/(name+'.json'))
                            with patch('aks.group_database._tune_group_request', side_effect=AssertionError('retiming')):
                                cached = tune_group_cached(group, arrays, configs, database=db, **options)
                            self.assertTrue(cached.reused)
                            bindings = {f'g{i}_{n}': a for i, values in enumerate(arrays) for n,a in values.items()}
                            bindings.update({f'out{i}': out[0] for i,out in enumerate(outputs)})
                            directory = export_program(cached.prepared, root/(name+'-program'), bindings=bindings)
                            arrays[0]['x'][...] += 7
                            expected = arrays[0]['x'].copy()+1
                            with patch('aks.runtime.Compiler.build', side_effect=AssertionError('recompilation')):
                                with ProgramBundle(directory).prepare(bindings, pool=pool) as loaded:
                                    loaded()
                                    np.testing.assert_array_equal(outputs[0][0],expected)
                                    np.testing.assert_array_equal(outputs[1][0],refs[1][1][0])
                            libraries = {b['path']:file_hash(b['path']) for row in report['candidates'] for b in row['binaries']}
                            self.assertTrue(all(libraries[b['path']]==b['sha256'] for row in report['candidates'] for b in row['binaries']))
                            records.append(dict(name=name,prepared=1,previous_candidates=2,
                                workspace_bytes=report['retained_workspace_bytes'],binaries=libraries))
            (root/'summary.json').write_text(json.dumps(dict(status='passed',records=records),indent=2)+'\n')


if __name__ == '__main__': unittest.main()
