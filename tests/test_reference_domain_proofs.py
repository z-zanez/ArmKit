"""Propagate checked view/store domains without removing failure paths."""
import unittest
from aks.atomic_memory import ATOMIC_BOUNDS_STATUS,_walk
from test_sve_reference_views import graph,sve,read_view
from test_sve_reference_strides import graph as store_graph,sve as store_program,strided_write

class ReferenceDomainProofTests(unittest.TestCase):
    def test_view_reads_keep_logical_check_and_prove_root_range(self):
        for kind in ('transpose','slice','reverse','nested','broadcast'):
            body=tuple(_walk(sve(graph(kind,source=read_view)).body))
            reads=[i for i in body if i.op=='reference_vector_read']
            self.assertTrue(reads)
            self.assertTrue(all(i.attrs.get('in_bounds') for i in reads))
            self.assertFalse(any(i.attrs.get('origin_in_bounds') for i in reads))
            self.assertTrue(any(i.op=='check' and i.attrs.get('status')==ATOMIC_BOUNDS_STATUS for i in body))

    def test_unchecked_identity_reads_do_not_acquire_range_facts(self):
        reads=[i for i in _walk(sve(graph('identity',source=read_view)).body)
               if i.op=='reference_vector_read']
        self.assertTrue(reads)
        self.assertFalse(any(i.attrs.get('in_bounds') for i in reads))

    def test_guarded_writes_keep_ordered_failure_paths(self):
        for view in ('root','transpose'):
            for stride in (-3,1,2,5):
                body=tuple(_walk(store_program(store_graph(stride,view=view,source=strided_write)).body))
                writes=[i for i in body if i.op=='reference_vector_write']
                self.assertTrue(writes)
                self.assertTrue(all(i.attrs.get('in_bounds') for i in writes))
                self.assertTrue(all(i.attrs.get('origin_in_bounds') for i in writes if i.attrs.get('contiguous')))
                self.assertTrue(any(i.op=='reference_write' for i in body))
