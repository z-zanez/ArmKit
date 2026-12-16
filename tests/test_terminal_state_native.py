"""Native replay of fused matrix exports into their loop-carried state."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Buffer, Schedule, bfloat16_dtype, input_tensor, kernel, load_block, store_block
from aks.runtime import Compiler
from aks.source_memory import buffer_input
from aks.testing import guarded_copy, guarded_empty


def accumulate(left: Buffer, right: Buffer, output: Buffer, count):
    value = load_block(output, (0, 0), output.shape) * 0
    for i in range(count):
        a = load_block(left, (0, 0), left.shape)
        b = load_block(right, (0, 0), right.shape)
        value = value * .5 + a @ b
    store_block(output, (0, 0), value)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeTerminalStateTests(unittest.TestCase):
    def test_guarded_matrix_state_replay_both_backends(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'terminal-native')
        graph = kernel(accumulate).trace(buffer_input('left', (17, 16), 'bf16'),
            buffer_input('right', (16, 33), 'bf16'), buffer_input('output', (17, 33)),
            input_tensor('count', (), 'i32'))
        schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard',
                            workspace_reuse=True, state_rotation=True)
        rng = np.random.default_rng(291029)
        left = guarded_copy(rng.normal(0, .1, (17, 16)).astype(bfloat16_dtype()))
        right = guarded_copy(rng.normal(0, .1, (16, 33)).astype(bfloat16_dtype()))
        for backend in ('c', 'llvm'):
            with self.subTest(backend=backend):
                with patch('aks.loop_state.eager_effect_token', return_value=False):
                    previous = compiler.build(graph, schedule=schedule, backend=backend)
                current = compiler.build(graph, schedule=schedule, backend=backend)
                self.assertLess(current.workspace_bytes, previous.workspace_bytes)
                outputs = [guarded_empty((17, 33), 'f4') for _ in range(2)]
                work = [guarded_empty((exe.workspace_bytes,), 'u1') for exe in (previous, current)]
                count = np.array(0, 'i4')
                calls = [exe.prepare(left=left.array, right=right.array, output=out.array,
                                     count=count, workspace=ws.array)
                         for exe, out, ws in zip((previous, current), outputs, work)]
                for trips in (-1, 0, 1, 3, 0):
                    count[...] = trips
                    for out in outputs:
                        out.array.fill(0)
                    for call in calls:
                        call()
                    np.testing.assert_array_equal(outputs[0].array.view('u4'), outputs[1].array.view('u4'))
                    factor = sum(.5**i for i in range(max(trips, 0)))
                    reference = left.array.astype('f8') @ right.array.astype('f8') * factor
                    np.testing.assert_allclose(outputs[1].array, reference, rtol=.003, atol=2e-6)
                    for value in (*outputs, *work):
                        value.check()
                    left.check(unchanged=True)
                    right.check(unchanged=True)


if __name__ == '__main__':
    unittest.main()
