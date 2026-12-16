"""Shared input traffic contributes to bounded output-fusion profitability."""
from dataclasses import replace
from pathlib import Path
import os
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel,Schedule,Target,input_tensor,select
from aks.output_fusion import output_groups
from aks.transforms import common_subexpressions

def graph(shape,count=10,dtype='f32',views=False):
    full=(*shape[:-1],shape[-1]+1) if views else shape
    inputs=[input_tensor('x'+str(i),full,dtype) for i in range(count)]
    values=[x[...,:-1]+x[...,1:] for x in inputs] if views else inputs
    yes=[select(x>0,x,0.) for x in values]
    no=[select(x<0,x,0.) for x in values]
    return common_subexpressions(Kernel('shared_input_cost',(sum(yes),sum(no))))

class FusionReadCostTests(unittest.TestCase):
    def test_shared_loads_justify_medium_frontier(self):
        for count in (9,10,16):
            kernel=graph((3,19),count)
            self.assertEqual([len(g) for g in output_groups(kernel.outputs,{})],[2])

    def test_register_limits_and_materialized_read_reuse(self):
        kernel=graph((3,19),17)
        self.assertEqual([len(g) for g in output_groups(kernel.outputs,{})],[1,1])
        kernel=graph((3,19),10)
        self.assertEqual([len(g) for g in output_groups(kernel.outputs,set(kernel.inputs))],[2])
        self.assertEqual([len(g) for g in output_groups(kernel.outputs,set(kernel.outputs))],[1,1])
        kernel=graph((3,19),9,'f64')
        self.assertEqual([len(g) for g in output_groups(kernel.outputs,{})],[1,1])

    def test_unrelated_reads_do_not_create_reuse(self):
        inputs=[input_tensor('x'+str(i),(3,19)) for i in range(20)]
        kernel=Kernel('independent_reads',(sum(inputs[:10]),sum(inputs[10:])))
        self.assertEqual([len(g) for g in output_groups(kernel.outputs,{})],[1,1])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm worker')
class NativeFusionReadCostTests(unittest.TestCase):
    def test_scalar_fp64_and_partitioned_calls(self):
        from aks.runtime import Compiler
        from aks.pool import NativePool
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'shared-read-cost')
        for dtype,count in (('f32',10),('f64',6)):
            numpy_dtype='f4' if dtype=='f32' else 'f8'
            if dtype == 'f64':
                from test_shared_load_fusion import graph as shared_arithmetic
                kernel=shared_arithmetic((7,19),count,dtype=dtype)
            else:
                kernel=graph((7,19),count,dtype)
            arrays={n.attr('name'):np.linspace(-2,2,7*95,dtype=numpy_dtype).reshape(7,95)[:,::5][:,::-1]+i*.125 for i,n in enumerate(kernel.inputs)}
            expected=kernel.interpret(**arrays)
            for backend in ('c','llvm'):
                for engine in ('scalar','sve'):
                    tile=(1,Target.host().sve_bits//32,1) if engine=='sve' else (16,32,32)
                    exe=compiler.build(kernel,backend=backend,schedule=Schedule(matrix_engine=engine,output_layout='strided',tile=tile))
                    storage=np.full((2,7,39),-13579.,dtype=numpy_dtype)
                    outputs=list(storage[:,:,1::2][:,:,::-1])
                    call=exe.prepare(**arrays,outputs=outputs)
                    for _ in range(2):
                        call()
                        for got,want in zip(outputs,expected):np.testing.assert_array_equal(got,want)
                        np.testing.assert_array_equal(storage[:,:,::2],-13579.)
        kernel=graph((11,19),10)
        arrays={n.attr('name'):np.linspace(-2,2,209,dtype='f4').reshape(11,19)+i*.125 for i,n in enumerate(kernel.inputs)}
        with NativePool(2,compiler=compiler) as pool:
            for backend in ('c','llvm'):
                schedule=Schedule(matrix_engine='sve',threads=2,task_rows=3,tile=(1,pool.target.sve_bits//16,1))
                exe=compiler.build(kernel,backend=backend,pool=pool,schedule=schedule)
                call=exe.prepare_launch(**arrays)
                for _ in range(2):
                    for got,want in zip(call(),kernel.interpret(**arrays)):np.testing.assert_array_equal(got,want)
