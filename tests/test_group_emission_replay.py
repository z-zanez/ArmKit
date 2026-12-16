"""Group search compilation reuse; callback clocks are not performance evidence."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks.compilation_reuse import _ACTIVE, emission_replay_scope
import test_group_tuning


class GroupEmissionReplayTests(unittest.TestCase):
    def setUp(self):
        self.f = test_group_tuning.GroupTuningTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def test_search_emits_each_member_once_and_releases_before_timing(self):
        import aks.runtime as runtime
        banks = []
        original = self.f.compiler.build
        def build(*args, **kwargs):
            bank = _ACTIVE.get().replay
            self.assertIsNotNone(bank)
            self.assertFalse(bank.collecting)
            banks.append(bank)
            return original(*args, **kwargs)
        def notify(index, phase):
            if phase == 'measurement':
                self.assertTrue(banks)
                self.assertTrue(all(not bank.active and not bank.values for bank in banks))
        with patch.object(self.f.compiler, 'build', side_effect=build), \
                patch.object(runtime, 'lower', wraps=runtime.lower) as lower, \
                patch('aks.group_tuning._notify', side_effect=notify):
            result = self.f.search()
        self.assertEqual(lower.call_count, 4)
        self.assertEqual(len({id(bank) for bank in banks}), 1)
        self.assertIsNone(_ACTIVE.get())
        self.assertEqual(result.report['selected'], 1)
        self.assertFalse(self.f.fixture.errors)

    def test_preflight_and_build_errors_release_the_bank(self):
        for method in ('inspect_group', 'build_group'):
            banks = []
            def fail(*args, **kwargs):
                banks.append(_ACTIVE.get().replay)
                raise RuntimeError('injected failure')
            with self.subTest(method=method), patch.object(self.f.compiler, method, side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, 'injected failure'):
                    self.f.search()
            self.assertEqual(len(banks), 1)
            self.assertFalse(banks[0].active)
            self.assertFalse(banks[0].values)
            self.assertIsNone(_ACTIVE.get())

    def test_results_match_without_replay_with_caller_workspace(self):
        def contract(result):
            return [(row['configuration'], row['preflight'], row['status'], row['samples_ns'])
                    for row in result.report['candidates']]
        for workspace in (None, np.empty(512, 'u1')):
            with patch('aks.group_tuning.emission_replay_scope',
                       side_effect=lambda c: emission_replay_scope(c, enabled=False)), \
                    patch('aks.group_tuning.compilation_scope', side_effect=lambda *a, **kw: nullcontext()):
                old = self.f.search(workspace=workspace)
            new = self.f.search(workspace=workspace)
            self.assertEqual(contract(old), contract(new))
            self.assertEqual(old.report['workspace_policy'], new.report['workspace_policy'])
            self.assertEqual(old.report['selected'], new.report['selected'])


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled native group search required')
class NativeGroupEmissionReplayTests(unittest.TestCase):
    def test_sources_binaries_replay_and_export(self):
        from aks import CpuTopology, ProgramBundle, export_program, tune_group
        from aks.group_policy import validate_group_report
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from test_group_equivalence import native_fixture
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'group-emission-replay'
        root.mkdir(parents=True)
        compiler = Compiler(cache_dir=root/'cache')
        records = []
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                for threads in (1, 2):
                    name = f'{backend}-{threads}'
                    group, configs, arrays, outputs, refs = native_fixture(backend, threads, True)
                    originals = [[a.copy() for a in row] for row in outputs]
                    options = dict(compiler=compiler, pool=pool, outputs=outputs, reference=refs,
                        rtol=0, atol=0, rounds=2, repetitions=3, warmups=0, objective='checked',
                        environment={'memory':'default allocator; compilation identity, not kernel timing'})
                    with patch('aks.group_tuning.emission_replay_scope',
                               side_effect=lambda c: emission_replay_scope(c, enabled=False)), \
                            patch('aks.group_tuning.compilation_scope', side_effect=lambda *a, **kw: nullcontext()):
                        old = tune_group(group, arrays, configs, **options)
                    with patch('subprocess.run', side_effect=AssertionError('identical code recompiled')):
                        new = tune_group(group, arrays, configs, **options)
                    def artifacts(result):
                        return [(r['preflight'], r['binaries'], r['status'], r.get('execution_identity'))
                                for r in result.report['candidates']]
                    self.assertEqual(artifacts(old), artifacts(new))
                    for result in (old, new): validate_group_report(result.report)
                    for row, original in zip(outputs, originals):
                        for array, saved in zip(row, original): np.testing.assert_array_equal(array, saved)
                    new.save(root/(name+'.json'))
                    bindings = {f'g{i}_{n}': a for i, values in enumerate(arrays) for n, a in values.items()}
                    bindings.update({f'out{i}': row[0] for i, row in enumerate(outputs)})
                    directory = export_program(new.prepared, root/(name+'-program'), bindings=bindings)
                    arrays[0]['x'][...] += 5
                    expected = arrays[0]['x'].copy()+1
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('recompilation')):
                        with ProgramBundle(directory).prepare(bindings, pool=pool) as loaded:
                            loaded()
                            np.testing.assert_array_equal(outputs[0][0], expected)
                            np.testing.assert_array_equal(outputs[1][0], refs[1][1][0])
                    records.append(dict(case=name, same_artifacts=True, recompiled=False,
                                        caller_restored=True, changed_input_export=True))
        (root/'report.json').write_text(json.dumps(dict(status='passed', records=records,
            scope='native correctness and binary identity; no kernel speedup claim'), indent=2)+'\n')
