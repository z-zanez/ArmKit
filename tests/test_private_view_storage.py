"""Native coverage for private-view storage mappings through ordinary source."""
from contextlib import ExitStack
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import jit


def view_chain(values, count, precision='f32', mode=0):
    state = values
    for iteration in range(count):
        if mode == 0:
            left, right = state[1, 2:5, :], state[-1].T
        elif mode == 1:
            left, right = state.reshape(4, 1, 17, 19)[:, 0][2], state[0].T
        elif mode == 2:
            left, right = state.transpose(0, 2, 1).reshape(4, 17, 19)[0], state[1].T
        else:
            left, right = state[0, ::-1, :], state[1, ::-1, :].T
        product = left.cast(precision) @ right.cast(precision)
        state = state * .25 + product.sum().sum() * .00001
    return state


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
class PrivateViewStorageTests(unittest.TestCase):
    def test_proven_gathers_at_allocation_boundaries(self):
        import numpy as np
        from aks import Schedule
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        from test_private_view_bounds import graph
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'bounds')
        random = np.random.default_rng(282)
        for backend in ('c', 'llvm'):
            for precision in ('f32', 'f16', 'bf16'):
                for offset in (0, 646):
                    with self.subTest(backend=backend, precision=precision, offset=offset):
                        kernel = graph(offset, dtype=precision)
                        schedule = Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                            bf16_mode='sme-standard' if precision == 'bf16' else 'strict')
                        with patch('aks.private_matrix_view.in_bounds', return_value=False):
                            old = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
                        new = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
                        self.assertLess(new.workspace_bytes, old.workspace_bytes)
                        data = guarded_copy(random.normal(0, .025, (4, 17, 19)).astype('f4'))
                        count = guarded_copy(np.array(1, 'i4'))
                        outputs = [guarded_empty(data.array.shape, 'f4') for _ in range(2)]
                        scratch = [guarded_empty(executable.workspace_bytes, 'u1') for executable in (old, new)]
                        calls = [executable.prepare(values=data.array,
                            count=count.array, outputs=(output.array,), workspace=workspace.array)
                            for executable, output, workspace in zip((old, new), outputs, scratch)]
                        for trips in (0, 1, 3):
                            count.array[...] = trips
                            data.array[...] *= .75
                            for call in calls:
                                call()
                            np.testing.assert_array_equal(outputs[0].array.view('u4'), outputs[1].array.view('u4'))
                            expected = kernel.interpret(values=data.array, count=count.array)[0]
                            np.testing.assert_allclose(outputs[1].array, expected, rtol=5e-5, atol=3e-6)
                            for guard in (data, count, *outputs, *scratch):
                                guard.check()

    def test_source_views_offsets_reordering_and_changed_inputs(self):
        import numpy as np
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'storage')
        random = np.random.default_rng(281)
        for backend in ('c', 'llvm'):
            for precision in ('f32', 'f16', 'bf16'):
                dtype = {'f32': 'f4', 'f16': 'f2', 'bf16': bfloat16_dtype()}[precision]
                for mode in range(4):
                    with self.subTest(backend=backend, precision=precision, mode=mode), ExitStack() as lifetime:
                        data = guarded_copy(random.normal(0, .025, (4, 17, 19)).astype('f4'))
                        count = guarded_copy(np.array(2, 'i4'))
                        outputs, calls, guards, handles = [], [], [data, count], []
                        for candidate in (False, True):
                            with ExitStack() as controls:
                                if not candidate:
                                    controls.enter_context(patch('aks.private_matrix_view._static_view', return_value=None))
                                    controls.enter_context(patch('aks.private_matrix_view.in_bounds', return_value=False))
                                entry = lifetime.enter_context(jit(view_chain, compiler=compiler, backend=backend))
                                handle = entry.compile(data.array, count.array, precision=precision, mode=mode)
                            output = guarded_empty(data.array.shape, 'f4')
                            scratch = guarded_empty((handle.workspace_bytes,), 'u1')
                            calls.append(lifetime.enter_context(handle.prepare(data.array, count.array,
                                precision=precision, mode=mode, outputs=output.array, workspace=scratch.array)))
                            outputs.append(output)
                            handles.append(handle)
                            guards.extend((output, scratch))
                        if mode == 3:
                            self.assertEqual(handles[0].workspace_bytes, handles[1].workspace_bytes)
                            self.assertEqual(handles[0].get_kernel_source(), handles[1].get_kernel_source())
                        for trips in (0, 1, 3):
                            count.array[...] = trips
                            data.array[...] *= .75
                            expected = data.array.astype('f8')
                            for iteration in range(trips):
                                if mode == 0:
                                    left, right = expected[1, 2:5, :], expected[-1].T
                                elif mode == 1:
                                    left, right = expected.reshape(4, 1, 17, 19)[:, 0][2], expected[0].T
                                elif mode == 2:
                                    left = expected.transpose(0, 2, 1).reshape(4, 17, 19)[0]
                                    right = expected[1].T
                                else:
                                    left, right = expected[0, ::-1, :], expected[1, ::-1, :].T
                                product = left.astype(dtype).astype('f8') @ right.astype(dtype).astype('f8')
                                expected = (expected * .25 + product.sum() * .00001).astype('f4').astype('f8')
                            calls[0]()
                            calls[1]()
                            np.testing.assert_array_equal(outputs[0].array.view('u4'), outputs[1].array.view('u4'))
                            np.testing.assert_allclose(outputs[1].array, expected, rtol=5e-5, atol=3e-6)
                            for guard in guards:
                                guard.check()
