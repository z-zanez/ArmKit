"""Leading dimensions preserve row locality and bounded intermediate storage."""
from contextlib import nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, for_loop, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.runtime import Compiler
from aks.testing import guarded_copy, guarded_empty
from test_auto_schedule import TARGET
from test_bounded_regions import schedule
from test_region_sme import walk


def recurrence(shape, order):
    x = input_tensor('x', shape)
    count = input_tensor('count', (), 'i32')
    axis = len(shape) - 1

    def body(i, state):
        p = (state - state.max(axis, keepdims=True)).exp()
        return p / p.sum(axis, keepdims=True, order=order)
    return Kernel('batch_rows', for_loop(count, x, body))


class BatchedRowIslandTests(unittest.TestCase):
    def test_selection_and_cross_batch_fallback(self):
        from llvmlite import binding
        for shape in ((2, 7, 33), (2, 3, 7, 65)):
            for order in ('ordered', 'reassociated'):
                program = lower_sve(recurrence(shape, order), schedule(False), TARGET)
                self.assertTrue(any(i.attrs.get('bounded_row_island') for i in walk(program.body)))
                binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()
                ArmCEmitter().emit(program)
        x = input_tensor('x', (2, 2, 33))
        count = input_tensor('count', (), 'i32')

        def body(i, state):
            p = state.exp()
            return p.transpose(1, 0, 2) / p.sum(2, keepdims=True)
        program = lower_sve(Kernel('cross_batch', for_loop(count, x, body)), schedule(False), TARGET)
        self.assertFalse(any(i.attrs.get('bounded_row_island') for i in walk(program.body)))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
    def test_native_semantics_and_storage(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'batched-row-islands')
        rng = np.random.default_rng(25431)
        for shape in ((2, 7, 33), (2, 3, 7, 65)):
            for order in ('ordered', 'reassociated'):
                graph = recurrence(shape, order)
                for backend in ('llvm', 'c'):
                    executables = []
                    for active in (False, True):
                        with nullcontext() if active else patch('aks.bounded_regions.lower_island', return_value=None):
                            executables.append(compiler.build(graph, backend=backend, schedule=schedule(False)))
                    self.assertLess(executables[1].workspace_bytes, executables[0].workspace_bytes)
                    x = guarded_copy(rng.normal(0, .2, shape).astype('f4'))
                    count = guarded_copy(np.array(0, 'i4'))
                    outputs = [guarded_empty(shape, 'f4') for _ in executables]
                    workspaces = [guarded_empty((exe.workspace_bytes,), 'u1') for exe in executables]
                    calls = [exe.prepare(x=x.array, count=count.array, outputs=(out.array,), workspace=work.array)
                             for exe, out, work in zip(executables, outputs, workspaces)]
                    for steps in (0, 1, 3):
                        x.array[:] = rng.normal(0, .2, shape)
                        count.array[...] = steps
                        for call in calls:
                            call()
                        np.testing.assert_array_equal(outputs[0].array, outputs[1].array)
                        expected = x.array.astype('f8')
                        for _ in range(steps):
                            p = np.exp(expected - expected.max(-1, keepdims=True))
                            expected = p / p.sum(-1, keepdims=True)
                        np.testing.assert_allclose(outputs[1].array, expected, rtol=3e-6, atol=3e-7)
                        for guard in (x, count, *outputs, *workspaces):
                            guard.check()


if __name__ == '__main__':
    unittest.main()
