import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel,Schedule,constant_table,for_loop,input_tensor
from aks.output_fusion import output_groups
from aks.runtime import Compiler
from aks.segmented import primitive
from aks.transforms import common_subexpressions


def updates(first,second,indices):
    left = primitive('take',first,indices,-1)
    right = primitive('take',second,indices,-1)
    common = (left*.5+right*.25).tanh()
    return common+left,common-right


def body(iteration,first,second,indices):
    return updates(first,second,indices)


class IndexedFusionTests(unittest.TestCase):
    def test_materialized_read_proof(self):
        first,second = input_tensor('first',(2,17)),input_tensor('second',(2,17))
        indices = constant_table(tuple(reversed(range(17))),'i32')
        graph = common_subexpressions(Kernel('indexed',updates(first,second,indices)))
        leaves = {node:(index*256,'f32') for index,node in enumerate(graph.inputs)}
        self.assertEqual([len(group) for group in output_groups(graph.outputs,leaves)],[2])
        self.assertEqual([len(group) for group in output_groups(graph.outputs,{})],[1,1])

    def test_public_assertion_is_not_crossed(self):
        first = input_tensor('first',(2,17))
        indices = input_tensor('indices',(17,),'i32')
        value = first.take(indices,axis=-1).tanh()
        graph = common_subexpressions(Kernel('checked',(value+1,value-1)))
        materialized = {node:(index*256,node.dtype.value) for index,node in enumerate(graph.inputs)}
        self.assertEqual([len(group) for group in output_groups(graph.outputs,materialized)],[1,1])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeIndexedFusionTests(unittest.TestCase):
    def test_nonspectral_reindexed_states(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'indexed-output')
        for backend in ('c','llvm'):
            for width in (1,7,17,65):
                rng = np.random.default_rng(width)
                arrays = dict(first=rng.normal(size=(2,width)).astype('f4')[:,::-1],second=rng.normal(size=(2,width)).astype('f4'))
                first,second = input_tensor('first',(2,width)),input_tensor('second',(2,width))
                indices = constant_table(tuple(reversed(range(width))),'i32')
                graph = Kernel('permuted_states',for_loop(5,(first,second),body,captures=(indices,)))
                calls = []
                for separate in (True,False):
                    if separate:
                        with patch('aks.output_fusion.output_groups',lambda outputs,*args:tuple(((index,output),) for index,output in enumerate(outputs))):
                            executable = compiler.build(graph,backend=backend,schedule=Schedule(matrix_engine='sve',tile=(1,16,1),state_rotation=True))
                    else:
                        executable = compiler.build(graph,backend=backend,schedule=Schedule(matrix_engine='sve',tile=(1,16,1),state_rotation=True))
                    calls.append(executable.prepare(**arrays))
                for repeat in range(2):
                    for array in arrays.values(): array[...] *= .5
                    expected = graph.interpret(**arrays)
                    for call in calls:
                        call()
                        for actual,wanted in zip(call.outputs,expected): np.testing.assert_allclose(actual,wanted,rtol=1e-5,atol=1e-6)
                    for before,after in zip(calls[0].outputs,calls[1].outputs):
                        np.testing.assert_array_equal(before.view('u4'),after.view('u4'))


if __name__=='__main__': unittest.main()
