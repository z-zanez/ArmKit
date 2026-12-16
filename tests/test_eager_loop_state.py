"""Effect ordering and old-state snapshots across private in-place updates."""
import unittest
import numpy as np
from aks import Kernel, for_loop, input_tensor, while_loop
from aks.assertions import after, assertion, assertion_status
from aks.ir import as_tensor
from aks.source_memory import buffer_input, memory_operation, memory_token
from test_inplace_loop_state import planned
from test_loop_state import program_for
from test_atomic_memory import NATIVE, host_function
from test_source_memory import invoke_program


def effect_graph(*, counted=True, dtype='f32', failure=False, transpose=False):
    x = input_tensor('x', (3, 3), dtype)
    count = input_tensor('count', (), 'i32')
    sink = buffer_input('sink', (1,), dtype)
    def update(i, a, sink):
        write = memory_operation(as_tensor(0, 'i32'), sink, 0, a.sum().sum(), operation='write')
        token = memory_token(write)
        if failure:
            token = assertion(token, i < 2, 'iteration limit', 'eager-state')
        value = a.T if transpose else a
        return after(token, value + 1)
    if counted:
        result = for_loop(count, x, update, captures=(sink,))
    else:
        result = while_loop(lambda i, a, end, sink: i < end,
            (count * 0, x), lambda i, a, end, sink: (i + 1, update(i, a, sink)),
            captures=(count, sink))[1]
    return Kernel('eager_state', result)


class EagerStateTests(unittest.TestCase):
    def test_eager_tokens_preserve_coordinates(self):
        x = input_tensor('x', (3, 3))
        self.assertEqual(planned(x, lambda i, a: after(as_tensor(0, 'i32'), a + 1)), {0})
        self.assertEqual(planned(x, lambda i, a: after(
            assertion(as_tensor(0, 'i32'), a.sum().sum() < 100, 'limit', 'proof'), a + 1)), {0})

    def test_lazy_token_values_and_permutations_remain_rejected(self):
        x = input_tensor('x', (3, 3))
        self.assertFalse(planned(x, lambda i, a: after(
            a.sum().sum().cast('i32', rounding='trunc', saturate=True), a + 1)))
        self.assertFalse(planned(x, lambda i, a: after(as_tensor(0, 'i32'), a.T + 1)))
        self.assertFalse(planned(x, lambda i, a: after(as_tensor(0, 'i32'),
            a + a.sum().sum().broadcast_to(a.shape))))
        self.assertEqual(planned((x, x + 1), lambda i, a, b: (
            after(as_tensor(0, 'i32'), a + 1), b + a)), {1})

    @unittest.skipUnless(NATIVE, 'scheduled LX2 required')
    def test_numerics_effects_assertions_and_replay(self):
        for dtype, numpy_dtype in (('f32', 'f4'), ('f64', 'f8'), ('i32', 'i4')):
            for counted in (False, True):
                for failure, transpose in ((False, False), (True, False), (False, True)):
                    graph = effect_graph(counted=counted, dtype=dtype, failure=failure, transpose=transpose)
                    for engine in (('scalar',) if dtype == 'f64' else ('scalar', 'sve')):
                        for backend in ('c', 'llvm'):
                            for rotate in (False, True):
                                with self.subTest(dtype=dtype, counted=counted, failure=failure,
                                                  transpose=transpose, engine=engine, backend=backend, rotate=rotate):
                                    program = program_for(graph, engine, rotate, True)
                                    with host_function(program, backend) as function:
                                        function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                                        for steps in (-1, 0, 1, 2, 4, 0):
                                            x = np.arange(9, dtype=numpy_dtype).reshape(3, 3)[:, ::-1]
                                            sink = np.array([-7], dtype=numpy_dtype)
                                            status, actual = invoke_program(function, graph,
                                                dict(x=x, count=np.array(steps, 'i4'), sink=sink))
                                            expected, expected_sink = x.copy(), -7
                                            for i in range(max(steps, 0)):
                                                expected_sink = expected.sum()
                                                if failure and i == 2:
                                                    break
                                                expected = (expected.T if transpose else expected) + 1
                                            self.assertEqual(sink[0], expected_sink)
                                            if failure and steps > 2:
                                                self.assertEqual(status, assertion_status('iteration limit', 'eager-state'))
                                            else:
                                                self.assertEqual(status, 0)
                                                np.testing.assert_array_equal(actual[0], expected)


if __name__ == '__main__':
    unittest.main()
