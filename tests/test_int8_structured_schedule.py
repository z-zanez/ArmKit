import unittest
from dataclasses import replace
from aks import Schedule
from aks.int8_pack_regions import select_schedule
from test_auto_schedule import TARGET
from test_int8_packed_words import graph
from test_packed_traversal import make_kernel
class SelectionTests(unittest.TestCase):
    def test_structured_uses_its_own_packing(self):
        for k in (17,64,65,66,67):
            for transpose in (False,True):
                g=graph(k,transpose,True)
                s=Schedule(matrix_engine='sme',tile=(16,32,32),workspace_reuse=True)
                self.assertEqual(select_schedule(g,s,TARGET),s)
    def test_plain_gemm_retains_existing_policy(self):
        s=Schedule(matrix_engine='sme',tile=(16,32,32))
        self.assertTrue(select_schedule(make_kernel(17,33,19,'i8'),s,TARGET)._int8_pack_regions)
        self.assertEqual(select_schedule(make_kernel(32,64,128,'i8'),s,TARGET),s)
        for dtype in ('f16','f32'):
            self.assertEqual(select_schedule(make_kernel(17,33,19,dtype),s,TARGET),s)
    def test_explicit_and_other_targets_are_preserved(self):
        g=graph(65,True,True)
        explicit=Schedule(matrix_engine='sme',tile=(16,32,32),_int8_pack_regions=True)
        self.assertEqual(select_schedule(g,explicit,TARGET),explicit)
        for target in (replace(TARGET,sve_bits=128),replace(TARGET,sme_bits=256)):
            s=Schedule(matrix_engine='sme',tile=(16,32,32))
            self.assertEqual(select_schedule(g,s,target),s)
