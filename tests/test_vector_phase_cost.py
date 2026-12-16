from copy import deepcopy
import unittest
from unittest.mock import patch

from aks.lowering import Instruction, Value
from aks.vector_phases import outline, phase_pressure, profitable
from test_vector_phases import fixture


def preceding_profitable(phase):
    data, predicates, work = phase_pressure(phase)
    return (data >= 16 or predicates >= 8) and work >= 256


class PhaseCostTests(unittest.TestCase):
    def test_low_or_unknown_pressure_skips_work_analysis(self):
        unknown = fixture()
        unknown.body[0].op = 'future_region'
        for program in (fixture(4), unknown):
            phase = Instruction('vector_phase', body=program.setup + [program.body[0]])
            with patch('aks.lowered_work.count_operations', side_effect=AssertionError('unneeded work analysis')):
                self.assertFalse(profitable(phase))

    def test_either_pressure_threshold_requires_the_original_work_threshold(self):
        phase = Instruction('vector_phase')
        for simd, predicates, should_count in ((15,7,False),(16,7,True),(15,8,True),(18,9,True)):
            for work in (0,255,256,257):
                with self.subTest(simd=simd,predicates=predicates,work=work):
                    with patch('aks.register_pressure.structured_simd_liveness',
                               return_value=dict(simd_values=simd,predicate_values=predicates)), \
                         patch('aks.lowered_work.count_operations',
                               return_value=dict(operations=dict(vector_results=dict(lower=work,upper=work)))) as count:
                        self.assertEqual(profitable(phase), should_count and work >= 256)
                        self.assertEqual(count.call_count, int(should_count))

    def test_selection_and_outlining_match_the_preceding_policy(self):
        for width in (1,4,15,16,18):
            for extent in (0,1,8,128,Value('dynamic','i64')):
                with self.subTest(width=width,extent=extent):
                    program = fixture(width,extent)
                    phase = Instruction('vector_phase',body=program.setup + [program.body[0]])
                    before = deepcopy(program)
                    self.assertEqual(profitable(phase),preceding_profitable(phase))
                    selected = outline(program)
                    with patch('aks.vector_phases.profitable',preceding_profitable):
                        self.assertEqual(selected,outline(program))
                    self.assertEqual(program,before)

    def test_diagnostic_still_reports_work_at_low_pressure(self):
        program = fixture(4,128)
        phase = Instruction('vector_phase',body=program.setup + [program.body[0]])
        data,predicates,work = phase_pressure(phase)
        self.assertLess(data,16)
        self.assertLess(predicates,8)
        self.assertGreater(work,256)
        self.assertFalse(profitable(phase))

    def test_unknown_work_retains_rejection(self):
        phase = Instruction('vector_phase')
        with patch('aks.register_pressure.structured_simd_liveness',
                   return_value=dict(simd_values=18,predicate_values=1)), \
             patch('aks.lowered_work.count_operations',return_value=dict(operations=None)):
            self.assertFalse(profitable(phase))


if __name__ == '__main__':
    unittest.main()
