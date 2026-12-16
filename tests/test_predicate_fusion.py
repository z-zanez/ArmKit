"""Account for shared predicate and data frontiers independently."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, input_tensor, select
from aks.output_fusion import output_groups
from aks.transforms import common_subexpressions


def mixed_frontier():
    values=[input_tensor('x'+str(i),(3,19)) for i in range(6)]
    low,high=values[0],-values[0]
    for i,value in enumerate(values):
        predicate=(value+2).sqrt()>1.+i*.05
        low=select(predicate,value,low)
        high=select(predicate,-value,high)
    return common_subexpressions(Kernel('mixed_predicate_frontier',(low,high)))


class PredicateFusionTests(unittest.TestCase):
    def test_mixed_frontier_uses_separate_banks(self):
        graph=mixed_frontier()
        self.assertEqual([len(group) for group in output_groups(graph.outputs,{})],[2])

    def test_predicate_frontier_remains_bounded(self):
        for count,expected in ((8,[2]),(9,[1,1])):
            values=[input_tensor('x'+str(i),(19,)) for i in range(count)]
            low,high=values[0]*0.,values[0]*0.+1.
            for i,value in enumerate(values):
                predicate=value.exp()>1.
                low=select(predicate,low+float(i+1),low-1.)
                high=select(predicate,high*.5,high+.25)
            graph=common_subexpressions(Kernel('predicate_budget',(low,high)))
            self.assertEqual([len(group) for group in output_groups(graph.outputs,{})],expected)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated SVE worker')
class NativePredicateFusionTests(unittest.TestCase):
    def test_shared_predicates_preserve_values_and_replay(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'predicate-fusion')
        graph=mixed_frontier()
        data={name:guarded_copy(np.linspace(-1,1,3*19,dtype='float32').reshape(3,19)+i*.05)
              for i,name in enumerate('x'+str(i) for i in range(6))}
        for backend in ('c','llvm'):
            executable=compiler.build(graph,backend=backend)
            outputs=[guarded_empty((3,19),'float32') for _ in range(2)]
            arrays={name:guarded.array for name,guarded in data.items()}
            call=executable.prepare(**arrays,outputs=tuple(g.array for g in outputs))
            for repeat in range(2):
                for value in arrays.values():value[:]+=np.float32(repeat*.125)
                expected=graph.interpret(**arrays)
                call()
                for got,want in zip(outputs,expected):
                    np.testing.assert_array_equal(got.array.view('uint32'),want.view('uint32'))
                for guarded in (*data.values(),*outputs):guarded.check()
