"""An ordinary exp value must not depend on exceptional neighboring lanes."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, input_tensor


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class ExpLaneIndependenceTests(unittest.TestCase):
    def test_neighbors_strides_tails_and_group_width(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        from test_sve_exp import check_exp
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'exp-lane-independence'
        compiler = Compiler(cache_dir=root/'cache')
        for backend in ('llvm', 'c'):
            for shape, width in (((4099,),16), ((4099,),64), ((4099,1),16), ((3,67),64)):
                with self.subTest(backend=backend,shape=shape,width=width):
                    plain = np.linspace(-.7,0,np.prod(shape),dtype='f4').reshape(shape)
                    normal = (np.arange(plain.size)%16 != 1).reshape(shape)
                    data = guarded_copy(plain)
                    out = guarded_empty(shape,'f4')
                    graph = Kernel('neighbor_independent_exp',input_tensor('x',shape).exp())
                    executable = compiler.build(graph,backend=backend,
                        schedule=Schedule(matrix_engine='sve',tile=(1,width,1)))
                    scratch = guarded_empty((executable.workspace_bytes,),'u1')
                    call = executable.prepare(x=data.array,outputs=(out.array,),workspace=scratch.array)
                    call(); baseline = out.array.copy()
                    for exceptional in (-1e30,-100.,88.,np.inf,-np.inf,np.nan):
                        data.array[...] = plain
                        data.array[~normal] = exceptional
                        call()
                        np.testing.assert_array_equal(out.array[normal].view('u4'),baseline[normal].view('u4'))
                        check_exp(out.array,data.array)
                        for g in (data,out,scratch):g.check()


if __name__ == '__main__':
    unittest.main()
