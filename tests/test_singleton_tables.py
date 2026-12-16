"""Singleton immutable tables use typed broadcasts, including tail vectors."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel,Schedule,Target,constant_table
from aks.arm import lower_sve
from aks.vector_phases import walk
from test_auto_schedule import TARGET

VALUES=(('f32',-0.),('f32',1.25),('f16',1.00048828125),
        ('bf16',1.00390625),('i8',-128),('u8',255),
        ('i32',-2147483648),('bool',True),('bool',False))

def graph(dtype,value,shape=(3,33)):
    return Kernel('singleton_table',constant_table((value,),dtype).broadcast_to(shape))

class SingletonTests(unittest.TestCase):
    def test_broadcasts_have_no_scalar_lane_assembly(self):
        for dtype,value in VALUES:
            program=lower_sve(graph(dtype,value),Schedule(matrix_engine='sve',tile=(1,16,1)),TARGET)
            operations=[i.op for i in walk(program.body)]
            self.assertNotIn('arm_lane_predicate',operations)
            self.assertNotIn('table_load',operations)

    def test_nonuniform_tables_are_not_splatted(self):
        table=constant_table((1.,2.,3.)).broadcast_to((5,3))
        program=lower_sve(Kernel('nonuniform_table',table),Schedule(matrix_engine='sve',tile=(1,16,1)),TARGET)
        self.assertTrue(any(i.op == 'arm_gather' and 'table' in i.attrs for i in walk(program.body)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled LX2 required')
class NativeSingletonTests(unittest.TestCase):
    def test_typed_broadcasts_views_and_tail_outputs(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'singleton')
        schedule=Schedule(matrix_engine='sve',tile=(1,Target.host().sve_bits//32,1))
        for backend in ('c','llvm'):
            for dtype,value in VALUES:
                table=constant_table((value,),dtype).broadcast_to((3,33))
                kernel=Kernel('singleton_outputs',(table,table.transpose(1,0)))
                exe=compiler.build(kernel,backend=backend,schedule=schedule)
                outputs=[guarded_empty(n.shape,n.dtype.numpy_name) for n in kernel.outputs]
                ws=guarded_empty((exe.workspace_bytes,),'u1')
                call=exe.prepare(outputs=tuple(o.array for o in outputs),workspace=ws.array)
                for _ in range(2):
                    call()
                    for got,expected in zip(outputs,kernel.interpret()):
                        np.testing.assert_array_equal(got.array.view('u'+str(got.array.itemsize)),
                                                      expected.view('u'+str(expected.itemsize)))
                    for guard in (*outputs,ws):guard.check()

    def test_empty_lookup_returns_fallback(self):
        from aks import input_tensor
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'singleton-empty')
        indices=np.array([-1,0,1,7,2147483647,-2147483648,0],'i4')
        kernel=Kernel('empty_lookup',constant_table(()).gather(
            input_tensor('i',indices.shape,'i32'),other=7))
        schedule=Schedule(matrix_engine='sve',tile=(1,Target.host().sve_bits//32,1))
        for backend in ('c','llvm'):
            exe=compiler.build(kernel,backend=backend,schedule=schedule)
            np.testing.assert_array_equal(exe(i=indices)[0],np.full(indices.shape,7,'f4'))
