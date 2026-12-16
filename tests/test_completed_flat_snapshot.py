"""Ordering wrappers preserve direct private snapshot vector access."""
import unittest
from aks import Kernel,Schedule,arange,input_tensor
from aks.assertions import after
from aks.sve_reduction import SVEReductionLowerer
from test_auto_schedule import TARGET
from test_region_sme import walk

class CompletedFlatSnapshotTests(unittest.TestCase):
    def test_flatten_and_gather_use_vector_snapshot_loads(self):
        for gather in (False,True):
            source=input_tensor('source',(3,7))
            token=input_tensor('token',(),'i32')
            view=after(token,source).reshape(21)
            if gather:view=view.gather(arange(19))
            lowerer=SVEReductionLowerer(Kernel('completed_flat',view),
                Schedule(matrix_engine='sve',tile=(1,16,1)),TARGET)
            lowerer.materialized[source]=(0,'f32')
            lowerer.materialized[token]=(128,'i32')
            body=[]
            offset=lowerer.const(body,0)
            pg=lowerer.emit(body,'arm_full_predicate','vpred')
            lowerer.vector_expression(view,(offset,),0,pg,body,{})
            operations=[i.op for i in walk(body)]
            self.assertNotIn('reduce',operations)
            self.assertTrue(any(op in operations for op in ('arm_workspace_load','arm_gather')))

    def test_uncompleted_ordering_wrapper_keeps_scalar_path(self):
        source=input_tensor('source',(3,7))
        token=input_tensor('token',(),'i32')
        view=after(token,source).reshape(21)
        lowerer=SVEReductionLowerer(Kernel('pending_flat',view),
            Schedule(matrix_engine='sve',tile=(1,16,1)),TARGET)
        lowerer.materialized[source]=(0,'f32')
        body=[]
        offset=lowerer.const(body,0)
        pg=lowerer.emit(body,'arm_full_predicate','vpred')
        lowerer.vector_expression(view,(offset,),0,pg,body,{})
        self.assertIn('reduce',[i.op for i in walk(body)])

if __name__=='__main__':unittest.main()
