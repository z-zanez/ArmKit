"""Binary pruning keeps execution contracts, references and report evidence."""

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from aks import (ConfirmationPolicy, Kernel, PreflightPolicy, Schedule, TuningConfig,
                 input_tensor, load_tuning_report, tune)
from aks.parallel import ParallelExecutable
from aks.runtime import CompilationEstimate, Executable
from aks.tuning import _json
from aks.tuning_equivalence import execution_identity
import test_tuning as tuning_tests


def native_configurations(backend, threads):
    # Strided output keeps the tail-only row traversal: split modes coincide
    # when each row is narrower than one vector. Contiguous rows may coalesce.
    return tuple(TuningConfig(Schedule(matrix_engine='sve', tile=(1, 16, 1), vector_loop=mode,
        output_layout='strided',
        threads=threads, task_policy='dynamic' if threads == 1 else 'static'), backend)
        for mode in ('split', 'split-full'))


class BinaryEquivalenceTests(unittest.TestCase):
    def test_native_fixture_configs_lower_to_matching_sources(self):
        from test_auto_schedule import TARGET, offline_compiler
        compiler = offline_compiler()
        for shape in ((3, 3), (9, 7), (17, 13)):
            x = input_tensor('x', shape)
            graph = Kernel('equivalent_tuning', x * 2 + 1)
            for backend in ('llvm', 'c'):
                for threads in (1, 2):
                    estimates = [compiler.inspect(graph, backend=backend, schedule=c.schedule, target=TARGET)
                                 for c in native_configurations(backend, threads)]
                    self.assertEqual(estimates[0], estimates[1])

    def test_contiguous_coalescing_can_distinguish_loop_modes(self):
        from test_auto_schedule import TARGET, offline_compiler
        compiler = offline_compiler()
        x = input_tensor('x', (9, 7))
        graph = Kernel('coalesced_modes', x * 2 + 1)
        for backend in ('llvm', 'c'):
            estimates = [compiler.inspect(graph, backend=backend,
                schedule=replace(c.schedule, output_layout='contiguous'), target=TARGET)
                for c in native_configurations(backend, 1)]
            self.assertNotEqual(estimates[0].source_hashes, estimates[1].source_hashes)

    def setUp(self):
        self.fixture = f = tuning_tests.TuningTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.metadata_change = lambda metadata, width: None
        base = f.build
        self.prepared = []

        def build(kernel, *, schedule, **kwargs):
            original = base(kernel, schedule=schedule, **kwargs)
            executable = object.__new__(Executable)
            executable._resolver = None
            executable.kernel, executable.library = kernel, original.library
            executable.workspace_bytes = original.workspace_bytes
            metadata = dict(abi=1, flags=['-O3'], target=None, schedule=schedule.to_dict(),
                kernel=kernel.to_dict(include_sources=False), workspace_bytes=original.workspace_bytes,
                source_sha256=str(schedule.tile), workspace_plan={'fixture': schedule.tile})
            self.metadata_change(metadata, schedule.tile[1])
            executable.metadata = dict(metadata=metadata)

            def prepare(**values):
                self.prepared.append(schedule.tile[1])
                return original.prepare(**values)
            executable.prepare = prepare
            return executable
        f.compiler.build = build
        f.compiler.inspect = lambda kernel, schedule, **kwargs: CompilationEstimate(
            f.workspaces.get(schedule.tile[1], 0), 100, 1, 1, ('0' * 64,))

    def saved(self, result, name='record'):
        path = Path(self.fixture.temp.name) / (name + '.json')
        result.save(path)
        self.assertEqual(load_tuning_report(path), result.report)
        return path

    def test_only_one_representative_is_prepared_or_timed(self):
        result = self.fixture.run_tune()
        self.assertEqual(self.prepared, [32])
        self.assertEqual(set(self.fixture.calls), {32})
        self.assertEqual(result.report['order'], [[0]] * 6)
        self.assertEqual([r['status'] for r in result.report['candidates']],
                         ['measured', 'binary-equivalent', 'binary-equivalent'])
        self.assertEqual(result.report['candidates'][1]['samples_ns'], [])
        self.saved(result)

    def test_confirmation_reference_precedes_lower_index_duplicates(self):
        result = self.fixture.run_tune(policy=ConfirmationPolicy(2), search_order=(1, 0, 2))
        self.assertEqual(self.prepared, [16])
        self.assertEqual(result.report['selected'], 2)
        self.assertEqual(result.report['confirmation']['status'], 'same-as-reference')
        self.assertEqual(result.report['candidates'][0]['equivalent_to'], 2)
        self.saved(result)

    def test_workspace_retains_only_representative_and_shared_scratch(self):
        self.fixture.workspaces = {32: 64, 64: 64, 16: 64}
        for index, extra in enumerate(({}, {'workspace': np.empty(64, 'u1')})):
            result = self.fixture.run_tune(preflight=PreflightPolicy(), workspace_limit=192, **extra)
            self.assertEqual(result.report['retained_workspace_bytes'], 64)
            self.assertEqual(sum(r['status'] == 'measured' for r in result.report['candidates']), 1)
            self.saved(result, str(index))

    def test_different_flags_requirements_and_workspace_are_not_equivalent(self):
        for field, value in (('flags', ['-O2']), ('target', {'features': ['sve']}), ('abi', 2)):
            self.metadata_change = lambda metadata, width: metadata.update({field: value}) if width == 64 else None
            result = self.fixture.run_tune()
            self.assertEqual([r['status'] for r in result.report['candidates']],
                             ['measured', 'measured', 'binary-equivalent'])
        self.metadata_change = lambda metadata, width: None
        self.fixture.workspaces = {64: 64}
        result = self.fixture.run_tune()
        self.assertEqual(result.report['candidates'][1]['status'], 'measured')

    def test_rehashed_corrupt_equivalence_is_rejected(self):
        result = self.fixture.run_tune()
        path = Path(self.fixture.temp.name) / 'invalid.json'
        for mutation in ('missing', 'reference', 'cycle', 'sample', 'flags', 'hash', 'configuration'):
            report = result.report
            row = report['candidates'][1]
            if mutation == 'missing': row.pop('execution_identity')
            elif mutation == 'reference': row['equivalent_to'] = 1
            elif mutation == 'cycle': row['equivalent_to'] = 2
            elif mutation == 'sample': row['samples_ns'] = [1]
            elif mutation == 'flags': row['execution_identity']['libraries'][0]['contract']['flags'] = ['-Ofast']
            elif mutation == 'hash': row['binaries'][0]['sha256'] = '0' * 64
            else: row['configuration']['schedule']['output_layout'] = 'strided'
            path.write_text(json.dumps(dict(report=report,
                sha256=hashlib.sha256(_json(report).encode()).hexdigest())))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                load_tuning_report(path)

    def test_parallel_task_order_mapping_and_policy_remain_distinct(self):
        config = TuningConfig(Schedule(threads=2, task_policy='static'))
        child = self.fixture.compiler.build(self.fixture.kernel, schedule=Schedule())
        second = self.fixture.compiler.build(self.fixture.kernel, schedule=Schedule())
        second.library = Path(self.fixture.temp.name) / 'different.so'
        second.library.write_bytes(b'different code')
        binaries = [dict(path=str(c.library), sha256=hashlib.sha256(c.library.read_bytes()).hexdigest())
                    for c in (child, second)]
        exe = object.__new__(ParallelExecutable)
        exe._shared, exe.children, exe.workspace_bytes = None, (child, second), 0
        exe.workspace_offsets = (0, 0)
        mapping = dict(tasks=[dict(start=0, stop=4), dict(start=4, stop=8)])
        exe.plan = SimpleNamespace(to_dict=lambda: deepcopy(mapping))
        first = execution_identity(config, exe, binaries)
        exe.children = (second, child)
        self.assertNotEqual(first, execution_identity(config, exe, binaries))
        exe.children = (child, second)
        mapping['tasks'].reverse()
        self.assertNotEqual(first, execution_identity(config, exe, binaries))
        mapping['tasks'].reverse()
        changed = replace(config, schedule=replace(config.schedule, task_policy='dynamic'))
        self.assertNotEqual(first, execution_identity(changed, exe, binaries))
        changed = replace(config, schedule=replace(config.schedule, tile=(16, 64, 32)))
        self.assertEqual(first, execution_identity(changed, exe, binaries))

        preparation = dict(workspace_bytes=0, regions=[dict(offset=0, users=[0, 1])])
        shared = SimpleNamespace(plan=SimpleNamespace(to_dict=lambda: deepcopy(preparation)))
        exe._shared = (shared, (child,))
        first = execution_identity(config, exe, binaries)
        preparation['regions'][0]['users'].reverse()
        self.assertNotEqual(first, execution_identity(config, exe, binaries))
        preparation['regions'][0]['users'].reverse()
        exe._shared = (shared, (child, second))
        self.assertNotEqual(first, execution_identity(config, exe, binaries))
        exe._shared = (shared, (child,))
        exe.workspace_offsets = (0, 64)
        self.assertNotEqual(first, execution_identity(config, exe, binaries))

    def test_custom_executables_are_not_pruned(self):
        original = self.fixture.build
        self.fixture.compiler.build = original
        result = self.fixture.run_tune()
        self.assertTrue(all(r['status'] == 'measured' for r in result.report['candidates']))
        self.assertTrue(all('execution_identity' not in r for r in result.report['candidates']))
        self.saved(result)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeBinaryEquivalenceTests(unittest.TestCase):
    def test_real_serial_parallel_confirmation_and_replay(self):
        from aks import CpuTopology, OperatorBundle, export_bundle, restore_tuning
        from aks.pool import NativePool
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'binary-equivalence'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root / 'cache')
            x = input_tensor('x', (9, 7))
            graph = Kernel('equivalent_tuning', x * 2 + 1)
            arrays = {'x': np.arange(9 * 7, dtype='f4').reshape(9, 7)}
            cpus = CpuTopology.host().select(2, policy='compact')
            with NativePool(2, cpus=cpus, compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    for threads in (1, 2):
                        configs = native_configurations(backend, threads)
                        options = dict(compiler=compiler, target=pool.target, pool=None if threads == 1 else pool,
                            reference=(arrays['x'] * 2 + 1,), rtol=0, atol=0,
                            environment={'scope': 'binary-equivalence-correctness'},
                            preflight=PreflightPolicy(), policy=ConfirmationPolicy(1))
                        result = tune(graph, arrays, configs, rounds=4, repetitions=2, warmups=1, **options)
                        rows = result.report['candidates']
                        self.assertEqual([r['status'] for r in rows], ['binary-equivalent', 'measured'])
                        self.assertEqual(result.report['order'], [[1]] * 4)
                        path = root / f'{backend}-{threads}.json'
                        result.save(path)
                        self.assertEqual(load_tuning_report(path), result.report)
                        arrays['x'][...] *= .5
                        options['reference'] = (arrays['x'] * 2 + 1,)
                        restored = restore_tuning(path, graph, arrays, configs,
                            **{k: v for k, v in options.items() if k not in ('preflight', 'policy')})
                        np.testing.assert_array_equal(restored.call()[0], options['reference'][0])
                        export_bundle(result.executable, root / f'{backend}-{threads}-bundle')
                        executable = OperatorBundle(root / f'{backend}-{threads}-bundle').load(
                            **({'pool': pool} if threads > 1 else {}))
                        np.testing.assert_array_equal(executable(**arrays)[0], options['reference'][0])
                        print('BINARY_EQUIVALENCE_PASS', backend, threads,
                              result.report['selected'], [r['status'] for r in rows], flush=True)


if __name__ == '__main__':
    unittest.main()
