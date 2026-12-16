"""Source ranking counts all reduction inputs, including indexed reductions."""
import copy
import math
import unittest
from aks import Kernel, input_tensor, for_loop
from aks.source_tile_work import source_cost, work_score


class SourceReductionWorkTests(unittest.TestCase):
    def matrix(self):
        return input_tensor('a', (3, 2)) @ input_tensor('b', (2, 4))

    def test_each_reduction_counts_input_domain_and_input_dtype(self):
        for dtype in ('f32', 'i32'):
            for operation in ('sum', 'max', 'min', 'argmax', 'argmin'):
                for axis in (0, 1, -1):
                    for keepdims in (False, True):
                        with self.subTest(dtype=dtype, operation=operation, axis=axis, keepdims=keepdims):
                            x = input_tensor('x', (5, 17), dtype)
                            reduced = getattr(x, operation)(axis, keepdims=keepdims)
                            graph = Kernel('reduced', (self.matrix(), reduced))
                            profile = source_cost(graph, (3, 2))
                            kind = 'float' if dtype == 'f32' else 'integer'
                            self.assertEqual(profile['counts']['tensor_elements_'+kind], 6*5*17)
                            other = 'integer' if kind == 'float' else 'float'
                            self.assertEqual(profile['counts'].get('tensor_elements_'+other, 0), 0)
                            self.assertEqual(profile['counts']['matrix_fmas'], 6*3*2*4)
                            self.assertEqual(profile['reduction_volume'], 'input-elements-v1')

    def test_empty_and_singleton_domains_are_not_output_volume(self):
        for shape in ((5, 0), (5, 1), (0, 17)):
            x = input_tensor('x', shape)
            profile = source_cost(Kernel('empty', (self.matrix(), x.sum(1))), (4,))
            self.assertEqual(profile['counts']['tensor_elements_float'], 4*math.prod(shape))

    def test_softmax_counts_reduction_consumption(self):
        x = self.matrix()
        e = (x-x.max(1, keepdims=True)).exp()
        y = e/e.sum(1, keepdims=True)
        profile = source_cost(Kernel('normalized', y), (7,))
        # Max, subtraction, exp, sum and division each consume a 3x4 domain.
        self.assertEqual(profile['counts']['tensor_elements_float'], 7*5*3*4)

    def test_loop_and_launch_factors_apply_to_reduction_inputs(self):
        x = input_tensor('x', (3, 4))
        for trips in (0, 1, 7):
            value = for_loop(trips, x, lambda i, state: state+state.sum(1, keepdims=True))
            graph = Kernel('loop_reduction', (self.matrix(), value))
            profile = source_cost(graph, (5,))
            # Each iteration consumes 12 elements in the sum and 12 in add.
            self.assertEqual(profile['counts'].get('tensor_elements_float', 0), 5*trips*24)

    def test_historical_profiles_keep_their_original_scores(self):
        x = self.matrix()
        profile = source_cost(Kernel('reduced', x.sum(1)), (2,))
        old = copy.deepcopy(profile)
        old.pop('reduction_volume')
        old['counts']['tensor_elements_float'] = 2*3
        self.assertEqual(work_score(profile, 16)-work_score(old, 16), 16*4*(2*3*4-2*3))
        bad = copy.deepcopy(profile)
        bad['reduction_volume'] = 'unsupported'
        with self.assertRaises(ValueError):
            work_score(bad, 16)
