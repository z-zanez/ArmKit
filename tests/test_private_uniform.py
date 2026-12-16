"""Uniform private loads preserve masks, empty predicates and state changes."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, arange, for_loop, gather, input_tensor
from aks import private_contiguous


def graph(dtype='f32', rows=17, columns=33, masked=False):
    x = input_tensor('x', (rows, columns), dtype)
    count = input_tensor('count', (), 'i32')
    offset = input_tensor('offset', (), 'i32')

    def body(i, state, start):
        index = (arange(rows) * columns + start + i).reshape(rows, 1).broadcast_to(state.shape)
        mask = (arange(columns) % 3).ne(0) if masked else True
        read = gather(state.reshape(rows * columns), index, mask=mask,
                      other=arange(columns).cast(dtype))
        return read + state if dtype == 'i32' else read * .125 + state * .5

    return Kernel('private_uniform_gather', for_loop(count, x, body, captures=(offset,)))


class PrivateUniformTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_native_masks_offsets_and_changing_state(self):
        import numpy as np
        from aks.runtime import Compiler, file_hash
        from aks.testing import guarded_copy, guarded_empty

        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'cache')
        rng = np.random.default_rng(110107)
        for backend in ('c', 'llvm'):
            for dtype in ('f32', 'i32'):
                for columns in (7, 33):
                    for masked in (False, True):
                        with self.subTest(backend=backend, dtype=dtype, columns=columns, masked=masked):
                            rows = 17
                            kernel = graph(dtype, rows, columns, masked)
                            schedule = Schedule(matrix_engine='sve', tile=(1, 64, 1),
                                                workspace_reuse=True, state_rotation=True)
                            with patch.object(private_contiguous, 'uniform', return_value=None):
                                before = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
                            original, choices = private_contiguous.uniform, []

                            def trace(*args):
                                result = original(*args)
                                choices.append(result is not None)
                                return result

                            with patch.object(private_contiguous, 'uniform', trace):
                                after = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
                            self.assertEqual(any(choices), columns == 33)
                            if columns == 7:
                                self.assertEqual(file_hash(before.library), file_hash(after.library))
                            storage = 'f4' if dtype == 'f32' else 'i4'
                            x = guarded_empty((rows, columns), storage)
                            count = guarded_copy(np.array(0, 'i4'))
                            offset = guarded_copy(np.array(0, 'i4'))
                            outputs = [guarded_empty(x.array.shape, storage) for _ in range(2)]
                            scratch = [guarded_empty(e.workspace_bytes, 'u1') for e in (before, after)]
                            calls = [e.prepare(x=x.array, count=count.array, offset=offset.array,
                                               outputs=(out.array,), workspace=ws.array)
                                     for e, out, ws in zip((before, after), outputs, scratch)]
                            for start, trips in ((0, -1), (0, 0), (0, 1), (7, 3), (-8, 2),
                                                 (10000, 1), (-10000, 1), (-2147483648, 2), (2147483640, 3)):
                                offset.array[...], count.array[...] = start, trips
                                x.array[...] = (rng.integers(-100, 100, x.array.shape) if dtype == 'i32'
                                                else rng.normal(0, .3, x.array.shape))
                                for ws in scratch:
                                    ws.array.fill(173)
                                for call in calls:
                                    call()
                                np.testing.assert_array_equal(outputs[0].array.view('u4'), outputs[1].array.view('u4'))
                                expected = kernel.interpret(x=x.array, count=count.array, offset=offset.array)[0]
                                np.testing.assert_array_equal(outputs[1].array, expected)
                                for guard in (x, count, offset, *outputs, *scratch):
                                    guard.check()


if __name__ == '__main__':
    unittest.main()
