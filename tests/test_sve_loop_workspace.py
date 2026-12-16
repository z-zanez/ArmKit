"""Automatic pooling must save storage and preserve the ordinary JIT path."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import jit
from aks.auto_schedule import _default_schedule
from test_auto_schedule import TARGET, offline_compiler
from test_conditional_destinations import coupled
from test_sve_loop_rotation import graph


def recurrence(x, y, steps, flag):
    for i in range(steps):
        if flag:
            x, y = x * .5 + y * .25, y * .5 - x * .25
        else:
            x, y = x * .25 - y * .5, y * .25 + x * .5
    return x, y


class WorkspaceSelectionTests(unittest.TestCase):
    def test_only_storage_saving_rotated_loops_enable_pooling(self):
        compiler = offline_compiler()
        for kernel, expected in ((coupled('while', 257), True),
                                 (coupled('for', 17), False),
                                 (graph(257, kind='while'), False)):
            for backend in ('c', 'llvm'):
                schedule = _default_schedule(kernel, compiler=compiler, target=TARGET,
                                             backend=backend, allow_host_queries=False)
                self.assertEqual(schedule.workspace_reuse, expected)
                if expected:
                    old = compiler.inspect(kernel, backend=backend, target=TARGET,
                                           schedule=replace(schedule, workspace_reuse=False))
                    new = compiler.inspect(kernel, backend=backend, target=TARGET, schedule=schedule)
                    self.assertLess(new.workspace_bytes, old.workspace_bytes)

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
    def test_ordinary_jit_without_schedule_and_explicit_reference(self):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'pooled-jit')
        inputs = dict(x=np.linspace(-1, 1, 257, dtype='f4'),
                      y=np.linspace(.25, .75, 257, dtype='f4'),
                      steps=np.array(0, 'i4'), flag=np.array(False))
        for backend in ('c', 'llvm'):
            schedules = []
            build = compiler.build
            def record(*args, **kwargs):
                schedules.append(kwargs['schedule'])
                return build(*args, **kwargs)
            with jit(recurrence, compiler=compiler, backend=backend) as function:
                with patch.object(compiler, 'build', record):
                    call = function.prepare(**inputs)
                selected = next(s for s in schedules if s.workspace_reuse and s.state_rotation)
                with jit(recurrence, compiler=compiler, backend=backend,
                         schedule=replace(selected, workspace_reuse=False)) as previous:
                    reference = previous.prepare(**inputs)
                    for steps in (0, 1, 8, 2):
                        for flag in (False, True):
                            inputs['steps'][...] = steps
                            inputs['flag'][...] = flag
                            for a, b in zip(call(), reference()):
                                np.testing.assert_array_equal(a.view('u4'), b.view('u4'))
                    reference.close()
                call.close()


if __name__ == '__main__':
    unittest.main()
