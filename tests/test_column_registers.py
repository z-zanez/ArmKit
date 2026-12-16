"""Register-carried extrema must remain closed across bank-loop boundaries."""
from unittest.mock import patch
import unittest

from aks import TensorType, Schedule, jit
from aks import column_banks
from aks.region_sme import RegionSMELowerer
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.vector_phases import walk
from test_auto_schedule import TARGET
from test_column_banks import centered, SME_AUTO


class ColumnRegisterTests(unittest.TestCase):
    def test_complete_even_and_odd_banks_emit_without_reduction_reloads(self):
        original, eligible = column_banks.lower, column_banks.eligible
        emitted = []
        def enable(driver, plan):
            with patch.object(driver, 'wide_column_banks_enabled', True, create=True), \
                    patch.object(column_banks, 'permits_wide_bank', return_value=True):
                return eligible(driver, plan)
        def candidate(l, **kwargs):
            result = original(l, **kwargs, carry_extrema=True)
            emitted.append(result)
            return result
        for m, n in ((32,32),(48,64),(64,96),(80,160)):
            with jit(centered, schedule=SME_AUTO) as fn:
                types = (TensorType((m,64),'f32'), TensorType((64,n),'f32'), TensorType((m,64),'f32'))
                bound, _, _ = fn._bind(types, {}, type_specs=True)
                graph, _ = fn._trace_bound(bound)
            emitted.clear()
            with patch.object(column_banks, 'eligible', enable):
                before = RegionSMELowerer(graph, Schedule(matrix_engine='sme'), TARGET, automatic=True).lower()
            with patch.object(column_banks,'eligible',enable), patch.object(column_banks,'lower',candidate):
                program = RegionSMELowerer(graph, Schedule(matrix_engine='sme'), TARGET, automatic=True).lower()
            self.assertTrue(emitted)
            self.assertTrue(any(i.attrs.get('column_register_extrema') for p in emitted for i in walk(p)))
            stores = lambda p: sum(bool(i.attrs.get('column_export_reduction')) for i in walk(p.body))
            self.assertGreater(stores(before), stores(program))
            self.assertGreater(stores(program), 0)
            inner = [i for p in emitted for i in walk(p) if i.op == 'for'
                     and any(child.op == 'arm_mopa' for child in i.body)]
            self.assertTrue(inner)
            self.assertTrue(all(i.attrs.get('unroll') is False for i in inner))
            ArmCEmitter().emit(program)
            ArmLLVMEmitter().emit(program)


if __name__ == '__main__': unittest.main()
