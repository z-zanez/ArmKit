import os
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, arange, for_loop, input_tensor, jit, kernel, select
from aks.arm import lower_sve
from aks.control_flow import loop_region
from aks.indexed_pairs import analyze


def exchange(x, levels):
    state = x
    for level in range(levels):
        position = arange(x.shape[-1])
        bit = 1 << level
        neighbor = state.take(position ^ bit, -1)
        state = select((position & bit).eq(0), state * .5 + neighbor, state - neighbor * .25)
    return state


class IndexedPairTests(unittest.TestCase):
    def test_one_state_checked_exchange(self):
        graph = kernel(exchange).trace(input_tensor('field', (3, 128)), levels=4)
        node = next(n for n in graph.nodes if n.op == 'loop_result')
        stages = analyze(node, loop_region(node))
        self.assertEqual([s.bit for s in stages], [0, 1, 2, 3])
        program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1,16,1)),
                            Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))
        def traverse(body):
            for ins in body:
                yield ins
                yield from traverse(ins.body)
        self.assertEqual([i.attrs['register_pair_stages'] for i in traverse(program.body)
                          if 'register_pair_stages' in i.attrs], [4])
        stage_loop = next(i for i in traverse(program.body) if 'register_pair_stages' in i.attrs)
        operations = [i.op for i in stage_loop.body]
        self.assertEqual(operations.count('arm_table_i32'), 4)
        self.assertEqual(operations.count('arm_workspace_load'), 1)
        self.assertEqual(operations.count('arm_workspace_store'), 1)

    def test_cross_pair_and_out_of_range_access_keep_generic_checks(self):
        x = input_tensor('field', (128,))
        for delta in (3,128):
            def update(i, state):
                return state + state.take(arange(128) ^ delta, -1)
            node = for_loop(4,x,update)
            self.assertIsNone(analyze(node,loop_region(node)))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2')
    def test_jit_matches_independent_recurrence(self):
        rng = np.random.default_rng(192)
        data = rng.standard_normal((3,128)).astype('f4')
        for backend in ('c','llvm'):
            with jit(exchange,backend=backend) as function:
                for x in (data,data[:,::-1]):
                    expected = x.copy()
                    idx = np.arange(128)
                    for level in range(4):
                        partner = expected[..., idx ^ (1<<level)]
                        expected = np.where((idx & (1<<level)) == 0,
                                            expected*.5+partner, expected-partner*.25)
                    actual = function(x,4)
                    np.testing.assert_array_equal(actual.view('u4'),expected.view('u4'))
