"""Conservative work bounds short-circuit only a proved phase threshold."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from aks.lowering import Instruction,Value
from aks.vector_phases import _enough_work,_minimum_work
from test_vector_phases import fixture


class PhaseThresholdTests(unittest.TestCase):
    def test_proved_outcomes_skip_precise_analysis(self):
        phase=Instruction('vector_phase')
        for low,high,expected in ((0,0,False),(0,255,False),(255,255,False),
                                  (256,256,True),(256,None,True),(300,400,True)):
            with self.subTest(low=low,high=high), \
                 patch('aks.lowered_work.count_operations',return_value=dict(
                     operations=dict(vector_results=dict(lower=low,upper=high)))) as counter, \
                 patch('aks.vector_phases._minimum_work',side_effect=AssertionError('unneeded exact count')):
                self.assertEqual(_enough_work(phase),expected)
                self.assertFalse(counter.call_args.kwargs['_partition_loops'])
                self.assertFalse(counter.call_args.kwargs['_correlated_loops'])

    def test_ambiguous_and_unknown_bounds_retain_precise_analysis(self):
        phase=Instruction('vector_phase')
        reports=(None,dict(vector_results=dict(lower=0,upper=None)),
                 dict(vector_results=dict(lower=255,upper=256)))
        for operations in reports:
            for actual in (0,255,256,4096):
                with self.subTest(operations=operations,actual=actual), \
                     patch('aks.lowered_work.count_operations',return_value=dict(operations=operations)), \
                     patch('aks.vector_phases._minimum_work',return_value=actual) as exact:
                    self.assertEqual(_enough_work(phase),actual>=256)
                    exact.assert_called_once_with(phase)

    def test_diagnostics_and_threshold_agree_on_bounded_programs(self):
        for width in (1,4,15,16,18):
            for extent in (0,1,8,128,Value('unknown','i64')):
                program=fixture(width,extent)
                phase=Instruction('vector_phase',body=program.setup+[program.body[0]])
                saved=deepcopy(phase)
                self.assertEqual(_enough_work(phase),_minimum_work(phase)>=256)
                self.assertEqual(phase,saved)

    def test_branch_partition_can_resolve_ambiguous_threshold(self):
        # Coarse bounds cannot prove that the first half of the iterations run.
        iv,limit,predicate=Value('i','i64'),Value('limit','i64'),Value('p','bool')
        vectors=[Instruction('arm_splat',Value(f'v{i}','vf32')) for i in range(32)]
        phase=Instruction('vector_phase',body=[Instruction('constant',limit,attrs={'value':8}),
            Instruction('for',attrs={'iv':iv,'extent':16},body=[
                Instruction('lt',predicate,(iv,limit)),Instruction('if',args=(predicate,),body=vectors)])])
        from aks.lowered_work import count_operations
        def bounds(item):return 'vector_results' if item.result is not None and item.result.dtype.startswith('v') else None
        coarse=count_operations(phase.body,_partition_loops=False,_correlated_loops=False,count_key=bounds)
        self.assertEqual(coarse['operations']['vector_results'],dict(lower=0,upper=512))
        self.assertEqual(_minimum_work(phase),256)
        self.assertTrue(_enough_work(phase))
        phase.body[0].attrs['value']=7
        self.assertFalse(_enough_work(phase))

    def test_unknown_control_and_zero_trips_never_supply_work(self):
        vector=Instruction('arm_splat',Value('v','vf32'))
        for block in ([Instruction('future_region',body=[vector])],
                      [Instruction('while',body=[vector])],
                      [Instruction('for',attrs={'extent':0},body=[vector]*512)]):
            phase=Instruction('vector_phase',body=block)
            self.assertFalse(_enough_work(phase))


if __name__=='__main__':unittest.main()
