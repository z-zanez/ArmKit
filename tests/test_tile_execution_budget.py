import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import ExecutionResources, FunctionBundle, Schedule, Target, Tile, jit
from aks.logical_tiles import choose
from aks.runtime import Compiler
from test_auto_schedule import TARGET
from test_candidate_plan_reuse import compiler


def prefix(x, width=Tile('x', 0)):
    return x[:width] * 2 + 1


class TileExecutionBudgetTests(unittest.TestCase):
    def bind(self, fn):
        return dict(fn._bind((np.arange(4096, dtype='f4'),), {}, trace=False)[2])['width'][1]

    def test_implicit_serial_budget_does_not_scale_with_affinity(self):
        expected = choose({'width': Tile('x', 0)}, {'x': (4096,)},
                          lanes=16, workers=1, cache_bytes=768 << 10)['width']
        for cpus in ({1}, set(range(32))):
            with self.subTest(cpus=len(cpus)), jit(prefix, compiler=compiler()) as fn:
                with patch.object(Target, 'host', return_value=TARGET), \
                     patch('os.sched_getaffinity', return_value=cpus, create=True), \
                     patch('aks.block_resources.worker_cache_bytes', return_value=768 << 10):
                    self.assertEqual(self.bind(fn), expected)
                self.assertEqual(fn._logical_tile_context.workers, 1)
                self.assertIsNone(fn.resources)
                self.assertIsNone(fn.pool)
                with patch.object(Target, 'host', side_effect=AssertionError('warm probe')):
                    self.assertEqual(self.bind(fn), expected)

    def test_explicit_pool_and_resources_remain_authoritative(self):
        for budget in (2, 7, 32):
            expected = choose({'width': Tile('x', 0)}, {'x': (4096,)},
                              lanes=16, workers=budget, cache_bytes=768 << 10)['width']
            for options in (dict(resources=ExecutionResources(TARGET, budget, 768 << 10)),
                            dict(pool=SimpleNamespace(target=TARGET, cpus=tuple(range(budget))))):
                with jit(prefix, compiler=compiler(), **options) as fn:
                    with patch.object(Target, 'host', side_effect=AssertionError('explicit target')), \
                         patch('aks.block_resources.worker_cache_bytes', return_value=768 << 10):
                        self.assertEqual(self.bind(fn), expected)
                    self.assertEqual(fn._logical_tile_context.workers, budget)

    def test_stale_estimate_is_replaced_by_actual_serial_budget(self):
        with jit(prefix, compiler=compiler(), target=TARGET) as fn:
            fn._logical_tile_context = ExecutionResources(TARGET, 32, 768 << 10)
            with patch('os.sched_getaffinity', side_effect=AssertionError('explicit target'), create=True):
                width = self.bind(fn)
            expected = choose({'width': Tile('x', 0)}, {'x': (4096,)},
                              lanes=16, workers=1, cache_bytes=256 << 10)['width']
            self.assertEqual(width, expected)
            self.assertEqual(fn._logical_tile_context, ExecutionResources(TARGET, 1, None))

    def test_explicit_schedule_budget_survives_lazy_pool_creation(self):
        with jit(prefix, compiler=compiler(), target=TARGET, schedule=Schedule(threads=3)) as fn:
            width = self.bind(fn)
            self.assertEqual(fn._logical_tile_context.workers, 3)
            fn.pool = SimpleNamespace(target=TARGET, cpus=(0, 1, 2))
            with patch('aks.block_resources.worker_cache_bytes', side_effect=AssertionError('warm probe')):
                self.assertEqual(self.bind(fn), width)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm required')
class NativeTileBudgetTests(unittest.TestCase):
    def test_serial_entry_matches_explicit_budget_and_deploys(self):
        from aks.block_resources import worker_cache_bytes
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'tile-budget'
        comp = Compiler(cache_dir=root / 'cache')
        target = Target.host()
        cpus = tuple(sorted(os.sched_getaffinity(0)))
        cache = worker_cache_bytes(cpus)
        x = np.arange(4096, dtype='f4')
        for backend in ('c', 'llvm'):
            with jit(prefix, compiler=comp, backend=backend) as implicit, \
                 jit(prefix, compiler=comp, backend=backend,
                     resources=ExecutionResources(target, 1, cache)) as explicit:
                first, second = implicit.compile(x), explicit.compile(x)
                self.assertEqual(first.argument_schema, second.argument_schema)
                self.assertEqual(first.kernel.digest, second.kernel.digest)
                self.assertEqual(first.workspace_bytes, second.workspace_bytes)
                self.assertIsNone(implicit.pool)
                width = dict(first.argument_schema)['width'][1]
                for values in (x, -x):
                    np.testing.assert_array_equal(implicit(values), values[:width] * 2 + 1)
                    np.testing.assert_array_equal(explicit(values), implicit(values))
                destination = first.export(root / backend)
                with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('recompiled')):
                    with FunctionBundle(destination).load() as loaded:
                        np.testing.assert_array_equal(loaded(x), x[:width] * 2 + 1)
                print('TILE_EXECUTION_BUDGET_PASS', backend, len(cpus), width, flush=True)
