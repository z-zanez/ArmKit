"""Scheduled validation of generic mixed-precision expression discovery."""

import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import (ConfirmationPolicy, CpuTopology, TuningDatabase, bfloat16_dtype,
                 load_tuning_report, plan_schedules, tune_auto)
from aks.auto_schedule import _composition_alternatives
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.tuning import _composition_plan
from aks.tuning_resources import PreflightPolicy
from test_mixed_composition import mixed_expression


CASES = (('f16', False, False), ('i8', False, False), ('i8', True, False),
         ('bf16', False, False), ('bf16', False, True))


def values_for(kernel):
    rng = np.random.default_rng(4091)
    values = {}
    for node in kernel.inputs:
        value = (rng.integers(-4, 5, size=node.shape) if node.dtype.value == 'i8'
                 else rng.uniform(-.25, .25, size=node.shape))
        values[node.attr('name')] = value.astype(node.dtype.numpy_name)[..., ::-1]
    return values


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeMixedCompositionTests(unittest.TestCase):
    def test_candidates_search_and_cache_replay(self):
        bfloat16_dtype()
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'mixed-composition'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler()
        records = []
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                for dtype, grouped, second_bfloat in CASES:
                    name = f'{backend}-{dtype}-grouped{int(grouped)}-second{int(second_bfloat)}'
                    kernel = mixed_expression(dtype, grouped=grouped, second_bfloat=second_bfloat,
                                              shape=(19, 37, 29, 11))
                    mode = 'sme-standard' if dtype == 'bf16' else 'strict'
                    values = values_for(kernel)
                    base = plan_schedules(kernel, compiler=compiler, target=pool.target, backend=backend,
                        bf16_mode=mode, output_layout='strided', threads=2)
                    discovered = _composition_alternatives(base, kernel, compiler, pool.target, pool)
                    configs = [c for c in discovered.configurations if c.partition is not None]
                    self.assertTrue(configs)
                    direct = []
                    for config in configs:
                        plan = _composition_plan(config, compiler, kernel, pool.target, pool)
                        executable = plan.build(compiler, pool=pool)
                        backing = [np.full((*o.shape[:-1], o.shape[-1]*2), 1234, 'f4')
                                   for o in kernel.outputs]
                        outputs = tuple(a[..., ::2][..., ::-1] for a in backing)
                        workspace = np.empty((executable.workspace_bytes+7)//8, 'u8').view('u1')
                        call = executable.prepare(**values, outputs=outputs, workspace=workspace,
                                                  buffer_checks='native', dispatch='native')
                        for replay in range(3):
                            if replay:
                                for a in values.values():
                                    a[...] = -a if a.dtype == np.dtype('i1') else a*.75
                            before = {key: value.copy() for key, value in values.items()}
                            expected = kernel.interpret(**values)
                            workspace.fill(0xA5)
                            for actual, reference in zip(call(), expected):
                                np.testing.assert_allclose(actual, reference, rtol=3e-3, atol=3e-5)
                            for a in backing:
                                np.testing.assert_array_equal(a[..., 1::2], 1234)
                            for key, a in values.items():
                                np.testing.assert_array_equal(a, before[key])
                        direct.append(dict(configuration=config.to_dict(), replays=3,
                                           workspace_bytes=executable.workspace_bytes))
                    # Reset magnitudes before timing; timings cover the complete expression.
                    values = values_for(kernel)
                    options = dict(compiler=compiler, target=pool.target, backend=backend, pool=pool,
                        bf16_mode=mode, output_layout='strided', reference=kernel.interpret(**values),
                        rtol=3e-3, atol=3e-5, environment={'memory': 'default-first-touch'},
                        rounds=4, repetitions=8, warmups=1, max_candidates=32, max_seconds=600,
                        objective='native', preflight=PreflightPolicy(),
                        policy=ConfirmationPolicy(reference_index=0, rounds=32))
                    database = TuningDatabase(root/(name+'.sqlite3'))
                    result = tune_auto(kernel, values, database=database, **options)
                    result.save(root/(name+'.json'))
                    self.assertEqual(load_tuning_report(root/(name+'.json')), result.report)
                    self.assertTrue(all(row['status'] == 'measured' for row in result.report['candidates']))
                    measured = [row['configuration'] for row in result.report['candidates']
                                if 'partition' in row['configuration']]
                    self.assertEqual(measured, [c.to_dict() for c in configs])
                    with patch('aks.native_timing.NativeTimer.measure', side_effect=AssertionError('retimed cache hit')):
                        restored = tune_auto(kernel, values, database=database, **options)
                    self.assertTrue(restored.reused)
                    for a in values.values():
                        a[...] = -a
                    for actual, reference in zip(restored.call(), kernel.interpret(**values)):
                        np.testing.assert_allclose(actual, reference, rtol=3e-3, atol=3e-5)
                    records.append(dict(name=name, direct=direct, cache_reused=restored.reused,
                                        selected=result.report['selected']))
                    print('MIXED_COMPOSITION_CASE_PASS', name, len(direct), flush=True)
        (root/'cases.json').write_text(json.dumps(dict(status='passed', cases=records,
            release_accepted=False), indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    unittest.main()
