import unittest
from unittest.mock import patch
from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sve
from test_auto_schedule import TARGET


class NeighborhoodTilesTests(unittest.TestCase):
    def test_odd_rows_and_columns_keep_the_arithmetic_tree(self):
        a = input_tensor('a', (11, 41), 'f64')
        c = input_tensor('c', (9,), 'f64')
        value = None
        for y in range(3):
            for x in range(3):
                term = a[y:y+9,x:x+39] * c[y*3+x]
                value = term if value is None else value + term
        graph = Kernel('weighted', value)
        schedule = Schedule(matrix_engine='sve', tile=(1,32,1))
        from aks.fp64_neighborhood import lower_neighborhood
        selected = []
        def record(*args):
            result = lower_neighborhood(*args)
            if result is not None:
                selected.append(result)
            return result
        with patch('aks.fp64_neighborhood.lower_neighborhood', side_effect=record):
            lower_sve(graph, schedule, TARGET)
        self.assertTrue(selected)
        def operations(body):
            for ins in body:
                yield ins.op
                yield from operations(ins.body)
        ops = set(operations(selected[0]))
        self.assertTrue({'arm_f64_mul','arm_f64_add','arm_f64_store'} <= ops)
        self.assertNotIn('arm_f64_fma', ops)
