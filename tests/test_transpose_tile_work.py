"""Tile-counted transpose admission preserves unrelated and explicit choices."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from aks import Kernel, Schedule, input_tensor
from aks.auto_schedule import _base_pointwise_parallel, _default_pointwise_parallel
from aks.jit import _plan_source
from test_auto_schedule import TARGET, offline_compiler


class TransposeTileWorkTests(unittest.TestCase):
    def test_partial_tile_threshold(self):
        compiler = offline_compiler()
        for backend in ('c', 'llvm'):
            for shape, workers in (((479, 529), 1), ((495, 513), 1),
                                   ((497, 513), 4), ((511, 511), 4),
                                   ((31, 8193), 4), ((8193, 31), 4),
                                   ((512, 256), 1), ((384, 384), 1)):
                graph = Kernel('transpose', input_tensor('x', shape).T)
                schedule, composition = _plan_source(graph, compiler, TARGET, backend, None, workers=32)
                self.assertIsNone(composition)
                self.assertEqual(schedule.threads, workers)
                self.assertEqual(schedule.matrix_engine, 'sme')
                self.assertEqual(compiler.inspect(graph, schedule=schedule, target=TARGET,
                                                  backend=backend).workspace_bytes, 0)

    def test_existing_parallel_and_other_graphs(self):
        compiler = offline_compiler()
        for backend in ('c', 'llvm'):
            for shape in ((512, 512), (1024, 1024), (511, 513)):
                x = input_tensor('x', shape)
                for expr in (x, x + 1, x.T + 1, x.T):
                    graph = Kernel('control', expr)
                    base = Schedule(matrix_engine='sve', tile=(1, 16, 1))
                    kwargs = dict(compiler=compiler, target=TARGET, backend=backend, workers=32)
                    previous = _base_pointwise_parallel(graph, base, **kwargs)
                    selected = _default_pointwise_parallel(graph, base, **kwargs)
                    if previous.threads > 1 or expr.op != 'transpose':
                        self.assertEqual(selected, previous)

    def test_explicit_and_small_worker_budgets(self):
        compiler = offline_compiler()
        graph = Kernel('transpose', input_tensor('x', (511, 513)).T)
        explicit = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        for backend in ('c', 'llvm'):
            self.assertEqual(_plan_source(graph, compiler, TARGET, backend, explicit, workers=32),
                             (explicit, None))
            for workers in (1, 2):
                kwargs = dict(compiler=compiler, target=TARGET, backend=backend, workers=workers)
                self.assertEqual(_default_pointwise_parallel(graph, explicit, **kwargs),
                                 _base_pointwise_parallel(graph, explicit, **kwargs))

    def test_unsupported_or_nonzero_workspace_falls_back(self):
        graph = Kernel('transpose', input_tensor('x', (511, 513)).T)
        base = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        for workspace in (1, 1 << 31):
            inspector = SimpleNamespace(inspect=lambda *args, **kwargs:
                                        SimpleNamespace(workspace_bytes=workspace))
            self.assertEqual(_default_pointwise_parallel(graph, base, compiler=inspector,
                             target=TARGET, backend='llvm', workers=32), base)
        for error in (ValueError('unsupported'), NotImplementedError('unsupported')):
            def reject(*args, **kwargs):
                raise error
            self.assertEqual(_default_pointwise_parallel(graph, base,
                compiler=SimpleNamespace(inspect=reject), target=TARGET, backend='llvm', workers=32), base)

    def test_missing_matrix_capability(self):
        graph = Kernel('transpose', input_tensor('x', (511, 513)).T)
        base = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        target = replace(TARGET, features=('sve', 'sve2'), sme_bits=None)
        inspector = SimpleNamespace(inspect=lambda *args, **kwargs: SimpleNamespace(workspace_bytes=0))
        self.assertEqual(_default_pointwise_parallel(graph, base, compiler=inspector,
                         target=target, backend='llvm', workers=32), base)


if __name__ == '__main__':
    unittest.main()
