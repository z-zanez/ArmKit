"""Vector effect wrappers must read an already-produced value snapshot."""
import unittest

from aks import Kernel, Schedule, input_tensor
from aks.assertions import after
from aks.ir import as_tensor
from aks.sve_reduction import SVEReductionLowerer
from test_auto_schedule import TARGET


class MaterializedAfterTests(unittest.TestCase):
    def test_vector_snapshot_does_not_recompute_wrapped_expression(self):
        for dtype in ('f32', 'f16', 'bf16', 'i32'):
            x = input_tensor('x', (3,17), dtype)
            value = after(as_tensor(0, 'i32'), x + 1)
            lowerer = SVEReductionLowerer(Kernel('snapshot', value),
                Schedule(matrix_engine='sve', tile=(1,16,1)), TARGET)
            lowerer.reserve_materialized(value)
            body = []
            indices = (lowerer.const(body,0),lowerer.const(body,0))
            pg = lowerer.emit(body,'arm_full_predicate','vpred')
            result = lowerer.vector_expression(value,indices,1,pg,body,{})
            load = next(i for i in body if i.result == result)
            self.assertEqual(load.op,'arm_workspace_load_i32' if dtype == 'i32' else 'arm_workspace_load')
            self.assertFalse(any(i.op in {'arm_add','arm_integer_add'} for i in body))

    def test_unmaterialized_wrapper_still_evaluates_value(self):
        x = input_tensor('x',(3,17))
        value = after(as_tensor(0,'i32'),x + 1)
        lowerer = SVEReductionLowerer(Kernel('unmaterialized',value),
            Schedule(matrix_engine='sve',tile=(1,16,1)),TARGET)
        body = []
        indices = (lowerer.const(body,0),lowerer.const(body,0))
        pg = lowerer.emit(body,'arm_full_predicate','vpred')
        result = lowerer.vector_expression(value,indices,1,pg,body,{})
        self.assertEqual(next(i for i in body if i.result == result).op,'arm_add')
