import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, constant_table, input_tensor
from aks.output_fusion import output_groups
from aks.runtime import Compiler
from aks.transforms import common_subexpressions


def graph_for(width, *, scalar=False):
    first, second = (input_tensor(name, (3, width)) for name in ('first', 'second'))
    count = 1 if scalar else width
    cosine = constant_table(tuple(.75 + .01*index for index in range(count)), 'f32')
    sine = constant_table(tuple(.25 - .01*index for index in range(count)), 'f32')
    return common_subexpressions(Kernel('coefficient_mix',
        (first*cosine - second*sine, first*sine + second*cosine)))


def separate(outputs, *args):
    return tuple(((index, output),) for index, output in enumerate(outputs))


class CoefficientFusionTests(unittest.TestCase):
    def test_column_tables_count_as_vector_loads(self):
        for width in (7, 17, 64, 129):
            graph = graph_for(width)
            self.assertEqual([len(group) for group in output_groups(graph.outputs, {})], [2])
            leaves = {node: (index*4096, 'f32') for index, node in enumerate(graph.inputs)}
            self.assertEqual([len(group) for group in output_groups(graph.outputs, leaves)], [2])

    def test_scalar_coefficients_do_not_claim_vector_savings(self):
        graph = graph_for(65, scalar=True)
        self.assertEqual([len(group) for group in output_groups(graph.outputs, {})], [1, 1])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeCoefficientFusionTests(unittest.TestCase):
    def test_nonspectral_mix_tails_strides_and_replay(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'coefficient-mix')
        for backend in ('c', 'llvm'):
            for width in (7, 17, 64, 129):
                rng = np.random.default_rng(width)
                arrays = dict(first=rng.normal(size=(3, width)).astype('f4')[:, ::-1],
                              second=rng.normal(size=(3, width)).astype('f4'))
                graph = graph_for(width)
                schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
                with patch('aks.output_fusion.output_groups', separate):
                    original = compiler.build(graph, backend=backend, schedule=schedule).prepare(**arrays)
                current = compiler.build(graph, backend=backend, schedule=schedule).prepare(**arrays)
                for repeat in range(2):
                    if repeat:
                        for value in arrays.values():
                            value[...] *= -.375
                    preserved = {name: value.copy() for name, value in arrays.items()}
                    original()
                    current()
                    expected = graph.interpret(**arrays)
                    for before, after, reference in zip(original.outputs, current.outputs, expected):
                        np.testing.assert_array_equal(before.view('u4'), after.view('u4'))
                        np.testing.assert_allclose(after, reference, rtol=1e-6, atol=1e-6)
                    for name, value in arrays.items():
                        np.testing.assert_array_equal(value, preserved[name])


if __name__ == '__main__':
    unittest.main()
