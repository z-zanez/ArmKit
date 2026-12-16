"""Terminal view preservation, automatic teams and legacy exported plans."""
from contextlib import nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, OperatorBundle, Schedule, Target, export_bundle, input_tensor
from aks.partition import _Rewrite, partition
from aks.jit import _plan_source
from test_auto_schedule import TARGET, offline_compiler


class TerminalViewTests(unittest.TestCase):
    def test_terminal_permutation_and_legacy_mapping(self):
        for shape in ((0, 7), (7, 0), (3, 5), (17, 31)):
            x = input_tensor('x', shape)
            values = np.arange(np.prod(shape), dtype='f4').reshape(shape)
            for expression in (x.T, x[:, ::-1].T, x.T.T):
                graph = Kernel('view', expression)
                for schedule in (Schedule(threads=4, task_rows=4),
                                 Schedule(threads=4, task_axis=1, task_rows=4),
                                 Schedule(threads=4, task_shape=(4, 4))):
                    new = partition(graph, schedule)
                    old = partition(graph, schedule, preserve_terminal_views=False)
                    self.assertNotEqual(new.to_dict(), old.to_dict())
                    for plan in (new, old):
                        output = np.empty(expression.shape, 'f4')
                        coverage = np.zeros(expression.shape, 'i4')
                        for task in plan.tasks:
                            bound = task.bind({'x': values})
                            plan.output_view(output, task)[...] = task.kernel.interpret(**bound)[0]
                            plan.output_view(coverage, task)[...] += 1
                        np.testing.assert_array_equal(output, graph.interpret(x=values)[0])
                        np.testing.assert_array_equal(coverage, 1)
                    self.assertTrue(all(t.kernel.outputs[0].op == 'transpose' for t in new.tasks))

    def test_nonterminal_views_and_copies_unchanged(self):
        x = input_tensor('x', (17, 31))
        for expression in (x, x.T + 1, x[:, ::-1], (x + 1).T):
            graph = Kernel('unchanged', expression)
            for schedule in (Schedule(threads=4, task_rows=4), Schedule(threads=4, task_shape=(4, 4))):
                self.assertEqual(partition(graph, schedule).to_dict(),
                    partition(graph, schedule, preserve_terminal_views=False).to_dict())
        for dtype in ('f16', 'bf16', 'f64', 'i8'):
            graph = Kernel('typed', input_tensor('x', (17, 31), dtype).T)
            schedule = Schedule(threads=4, task_rows=4)
            self.assertEqual(partition(graph, schedule).to_dict(),
                partition(graph, schedule, preserve_terminal_views=False).to_dict())

    def test_bounded_teams_and_explicit_schedule(self):
        compiler = offline_compiler()
        for backend in ('c', 'llvm'):
            for shape, workers in (((257, 509), 1), ((511, 513), 4), ((512, 512), 8),
                                   ((513, 1021), 8), ((1023, 1025), 16), ((1025, 1025), 32)):
                graph = Kernel('transpose', input_tensor('x', shape).T)
                selected, composition = _plan_source(graph, compiler, TARGET, backend, None, workers=32)
                self.assertIsNone(composition)
                self.assertEqual(selected.threads, workers)
                explicit = Schedule(matrix_engine='sve', tile=(1, 16, 1))
                self.assertEqual(_plan_source(graph, compiler, TARGET, backend, explicit, workers=32),
                                 (explicit, None))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires LX2 allocation')
class NativeTerminalViewTests(unittest.TestCase):
    def test_old_new_exports_reload_and_reject_invalid_plans(self):
        from aks.runtime import Compiler
        from aks.pool import NativePool
        original_init = _Rewrite.__init__
        def legacy_init(self, **kwargs):
            original_init(self, preserve_terminal_views=False)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compiler = Compiler(cache_dir=root/'cache')
            target = Target.host()
            x = input_tensor('x', (65, 127))
            graph = Kernel('terminal', x.T)
            values = np.arange(65*127, dtype='f4').reshape(65, 127)
            with NativePool(4, compiler=compiler) as pool:
                for backend in ('c', 'llvm'):
                    for layout, schedule in enumerate((
                        Schedule(matrix_engine='sve', tile=(1, 16, 1), threads=4, task_rows=32),
                        Schedule(matrix_engine='sve', tile=(1, 16, 1), threads=4, task_axis=1, task_rows=32),
                        Schedule(matrix_engine='sve', tile=(1, 16, 1), threads=4, task_shape=(32, 32)))):
                        for old in (False, True):
                            destination = root/f'{backend}-{layout}-{old}'
                            with patch.object(_Rewrite, '__init__', legacy_init) if old else nullcontext():
                                executable = compiler.build(graph, backend=backend, schedule=schedule,
                                                            target=target, pool=pool)
                                export_bundle(executable, destination)
                            with patch.object(Compiler, '__init__', side_effect=AssertionError('reload compiled')):
                                bundle = OperatorBundle(destination)
                                self.assertEqual(bundle.plan.to_dict(), executable.plan.to_dict())
                                loaded = bundle.load(pool=pool)
                                for inputs in (values, values[::-1, ::-1], np.asfortranarray(values)):
                                    output = np.empty(values.shape[::-1], 'f4')
                                    loaded.prepare(x=inputs, outputs=(output,))()
                                    np.testing.assert_array_equal(output.view('u4'), inputs.T.view('u4'))
                            path = destination/'manifest.json'
                            manifest = json.loads(path.read_text())
                            manifest['plan']['tasks'][0]['kernel_digest'] = '0'*64
                            path.write_text(json.dumps(manifest))
                            with self.assertRaisesRegex(ValueError, 'parallel plan'):
                                OperatorBundle(destination)


if __name__ == '__main__':
    unittest.main()
