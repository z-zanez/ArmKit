"""Scalar address formation retains non-prefix pointer guards."""
import unittest
from aks import input_tensor
from aks.source_memory import buffer_input
from aks.atomic_memory import _walk
from test_sve_reference import program,linear_snapshot,rectangle
class ScalarOriginTests(unittest.TestCase):
    def test_nonprefix_total_origin_keeps_guard_without_vector_extraction(self):
        graph=linear_snapshot.trace(buffer_input('buffer',(64,),'i32'),
              input_tensor('origin',(),'i32'),input_tensor('mask',(37,),'bool'))
        lowered=program(graph)
        reads=[i for i in _walk(lowered.body) if i.op=='reference_vector_read']
        self.assertTrue(reads)
        self.assertTrue(all(i.attrs.get('contiguous') for i in reads))
        self.assertFalse(any(i.attrs.get('origin_in_bounds') for i in reads))
        self.assertFalse(any(i.op=='arm_extract' for i in _walk(lowered.body)))
    def test_rectangular_masks_do_not_claim_origin_in_bounds(self):
        graph=rectangle.trace(buffer_input('buffer',(5,23),'f32'),
              input_tensor('row',(),'i32'),input_tensor('column',(),'i32'))
        lowered=program(graph)
        self.assertFalse(any(i.attrs.get('origin_in_bounds') for i in _walk(lowered.body)))
        self.assertFalse(any(i.op=='arm_extract' for i in _walk(lowered.body)))
