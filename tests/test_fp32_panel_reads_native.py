"""Native snapshot and loop semantics of direct FP32 consumer panels."""
from contextlib import ExitStack
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Schedule, jit
from aks import fp32_panel_reads
from test_fp32_operand_native import source


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativePanelTests(unittest.TestCase):
    def test_fresh_inputs_overwrite_and_control_flow(self):
        import numpy as np
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'fp32-panel-native')
        rng = np.random.default_rng(291061)
        config = Schedule(matrix_engine='sme', tile=(32, 32, 32), workspace_reuse=True, state_rotation=True)
        for backend in ('c', 'llvm'):
            with ExitStack() as stack:
                calls, buffers, selected = [], [], []
                count, limit, enabled = np.array(1, 'i4'), np.array(3, 'i4'), np.array(True, '?')
                for active in (False, True):
                    a = guarded_copy(np.zeros((64, 32), 'f4'))
                    w = guarded_copy(np.zeros((64, 64), 'f4'))
                    output = guarded_empty((32, 64), 'f4')
                    fn = stack.enter_context(jit(source, compiler=compiler, backend=backend, schedule=config))
                    prior = fp32_panel_reads.plan
                    def track(*args):
                        answer = prior(*args)
                        selected.extend(answer)
                        return answer
                    with patch.object(fp32_panel_reads, 'plan', track if active else lambda *args: {}):
                        compiled = fn.compile(a.array, w.array, output.array, count, limit, enabled)
                    workspace = guarded_empty((compiled.workspace_bytes,), 'u1')
                    calls.append(stack.enter_context(compiled.prepare(a.array, w.array, output.array,
                        count, limit, enabled, workspace=workspace.array)))
                    buffers.append((a, w, output, workspace))
                self.assertTrue(selected)
                for live, trips in ((False, 2), (True, -1), (True, 0), (True, 1), (True, 2)):
                    enabled[...] = live; count[...] = trips
                    initial = rng.normal(0, .05, (64, 32)).astype('f4')
                    weight = rng.normal(0, .05, (64, 64)).astype('f4')
                    for call, (a, w, output, workspace) in zip(calls, buffers):
                        a.array[...] = initial; w.array[...] = weight; output.array.fill(-17)
                        call()
                        for guard in (a, w, output, workspace): guard.check()
                    for index in (0, 1, 2):
                        np.testing.assert_array_equal(buffers[0][index].array.view('u4'),
                                                      buffers[1][index].array.view('u4'))
                    if live and trips > 0:
                        left = initial.T if trips == 1 else np.zeros((32, 64), 'f4')
                        expected = np.exp(left * .25 + .1) @ weight
                        np.testing.assert_allclose(buffers[1][2].array, expected, rtol=1e-4, atol=3e-6)
                    else:
                        np.testing.assert_array_equal(buffers[1][2].array, -17)
