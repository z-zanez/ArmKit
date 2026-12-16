"""Pure coordinate predicates must not force affine neighborhoods to pack."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, arange, input_tensor, select
from aks.arm import lower_sve
from aks.sve_affine_reads import eligible


def kernel(rows,width,dtype='f32'):
    x=input_tensor('x',(rows+2,width+2),dtype)
    center,north,south=x[1:-1,1:-1],x[:-2,1:-1],x[2:,1:-1]
    row=arange(rows).reshape((rows,1))
    col=arange(width).reshape((1,width))
    active=((row>0)&(col<width-1)) | ((row==0)^(col==0))
    low=select(active & (north<center),north,center)
    low=select((~active)&(south<low),south,low)
    high=select(active & (north>center),north,center)
    high=select((~active)&(south>high),south,high)
    return Kernel('predicated_neighbors',(low,high))


class PredicatedNeighborhoodTests(unittest.TestCase):
    def test_coordinate_and_boolean_operations_keep_affine_path(self):
        graph=kernel(7,19)
        schedule=Schedule(matrix_engine='sve',tile=(1,16,1),output_layout='strided')
        self.assertTrue(eligible(graph,schedule))
        target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        self.assertEqual(lower_sve(graph,schedule,target).workspace_bytes,0)

    def test_reductions_and_boolean_inputs_still_decline(self):
        x=input_tensor('x',(3,19))
        mask=input_tensor('mask',(1,19),'bool')
        graph=Kernel('external_mask',select(mask,x[:1],x[1:2]))
        self.assertFalse(eligible(graph,Schedule(matrix_engine='sve')))
        a=input_tensor('a',(3,19))
        graph=Kernel('reduction_neighbor',(a[:1]+a[1:2]).sum(1))
        self.assertFalse(eligible(graph,Schedule(matrix_engine='sve')))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated SVE worker')
class NativePredicatedNeighborhoodTests(unittest.TestCase):
    def test_coordinate_predicates_tails_strides_special_values_and_guards(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'predicated-neighbors')
        for rows,width in ((1,7),(7,19),(5,33)):
            for dtype,npdtype in (('f32','float32'),('i32','int32')):
                graph=kernel(rows,width,dtype)
                raw=np.arange((rows+2)*(width+2)*2,dtype=npdtype).reshape(rows+2,2*(width+2))
                if dtype=='f32':
                    raw.flat[::11]=np.nan
                    raw.flat[1::17]=-0.
                    raw.flat[2::19]=np.inf
                    raw.flat[3::23]=-np.inf
                data=guarded_copy(raw)
                for backend in ('c','llvm'):
                    schedule=Schedule(matrix_engine='sve',tile=(1,16,1),output_layout='strided')
                    executable=compiler.build(graph,backend=backend,schedule=schedule)
                    self.assertEqual(executable.workspace_bytes,0)
                    for step in (1,2,-1,-2):
                        view=data.array[:,::step][:,:width+2]
                        output=[guarded_empty((rows,width*2),npdtype) for _ in range(2)]
                        views=tuple(o.array[:,::2] for o in output)
                        before=data.array.copy()
                        expected=graph.interpret(x=view)
                        call=executable.prepare(x=view,outputs=views)
                        for _ in range(2):
                            for out in output:out.array.fill(97)
                            call()
                            for out,got,ref in zip(output,views,expected):
                                np.testing.assert_array_equal(got,ref)
                                self.assertTrue(np.all(out.array[:,1::2]==97))
                                out.check()
                        np.testing.assert_array_equal(data.array.view('uint32'),before.view('uint32'))
                        data.check()
