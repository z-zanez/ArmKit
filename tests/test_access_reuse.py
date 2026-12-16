"""Immutable ABI facts never replace live metadata and buffer checks."""
from contextlib import contextmanager
from dataclasses import FrozenInstanceError
import gc
import unittest
from unittest.mock import patch
import weakref
import numpy as np
from aks import Kernel
from aks.ir import Tensor, input_tensor as input, as_tensor as constant
from aks import access
from aks.access import access_metadata, bound_accesses, input_accesses, validate_access_metadata
from test_source_memory import effectful_regions


def previous_input_accesses(kernel):
    effects = accesses(kernel) if any(is_reference(n) for n in kernel.inputs) else {}
    return tuple(InputAccess(n.attr('name'), is_reference(n),
                             *(effects.get(n.attr('name'), (False, False))
                               if is_reference(n) else (True, False)))
                 for n in kernel.inputs)


@contextmanager
def preceding():
    # Preserve imported function identities and use the original module globals.
    original = access.input_accesses.__code__
    access.input_accesses.__code__ = previous_input_accesses.__code__
    try:
        yield
    finally:
        access.input_accesses.__code__ = original


class AccessReuseTests(unittest.TestCase):
    def test_values_serialization_and_fresh_metadata(self):
        graphs=[effectful_regions(kind) for kind in ('conditional','loop','while')]
        x=input('x',(7,), 'f32')
        graphs.extend((Kernel('pure',x+1),Kernel('constant_only',constant(3,'i32'))))
        for graph in graphs:
            before=graph.to_json();digest=graph.digest
            with preceding():
                expected=input_accesses(graph);metadata=access_metadata(graph)
            with patch('aks.access._derive_input_accesses',wraps=access._derive_input_accesses) as derive:
                first=input_accesses(graph)
                self.assertEqual(first,expected)
                self.assertIs(input_accesses(graph),first)
                self.assertEqual(derive.call_count,1)
                self.assertEqual(access_metadata(graph),metadata)
            self.assertEqual(graph.to_json(),before)
            self.assertEqual(graph.digest,digest)
            clone=Kernel.from_json(before)
            self.assertEqual(input_accesses(clone),first)
            if first:
                self.assertIsNot(input_accesses(clone)[0],first[0])
                with self.assertRaises(FrozenInstanceError):first[0].write=True
            if metadata:
                changed=access_metadata(graph);changed['input_access'][0]['write']=True
                self.assertEqual(access_metadata(graph),metadata)

    def test_custom_nodes_and_kernels_recompute(self):
        class CustomKernel(Kernel):pass
        class CustomTensor(Tensor):pass
        x=input('x',(7,), 'f32')
        custom=CustomTensor(x.op,x.type,x.args,x.attrs,x.source)
        for graph in (CustomKernel('custom_kernel',x+1),Kernel('custom_node',custom+1)):
            self.assertFalse(graph._has_standard_nodes)
            with patch('aks.access._derive_input_accesses',wraps=access._derive_input_accesses) as derive:
                self.assertEqual(input_accesses(graph),input_accesses(graph))
                self.assertEqual(derive.call_count,2)
            self.assertNotIn('_input_accesses',graph.__dict__)

    def test_failure_retries_and_no_graph_retention(self):
        graph=effectful_regions('loop')
        with patch('aks.access._derive_input_accesses',side_effect=RuntimeError('retry')):
            with self.assertRaisesRegex(RuntimeError,'retry'):input_accesses(graph)
        self.assertNotIn('_input_accesses',graph.__dict__)
        records=input_accesses(graph)
        self.assertTrue(records)
        ref=weakref.ref(graph);del graph;gc.collect()
        self.assertIsNone(ref())

    def test_current_bindings_and_arity(self):
        graph=effectful_regions('while')
        records=input_accesses(graph)
        for _ in range(2):
            arrays=tuple(np.zeros(n.shape,n.dtype.numpy_name) for n in graph.inputs)
            outputs=tuple(np.zeros(n.shape,n.dtype.numpy_name) for n in graph.outputs)
            reads,writes=bound_accesses(graph,arrays,outputs)
            self.assertEqual(tuple(map(id,reads)),tuple(id(a) for a,r in zip(arrays,records) if r.read))
            self.assertEqual(tuple(map(id,writes)),tuple(id(a) for a,r in zip(arrays,records) if r.write)+tuple(map(id,outputs)))
        with self.assertRaisesRegex(ValueError,'arity'):bound_accesses(graph,arrays[:-1],outputs)
        with self.assertRaisesRegex(ValueError,'arity'):bound_accesses(graph,arrays,outputs[:-1])

    def test_artifact_metadata_is_always_validated(self):
        graph=effectful_regions('conditional')
        metadata=access_metadata(graph)
        validate_access_metadata(graph,metadata)
        metadata['input_access'][0]['read']=int(metadata['input_access'][0]['read'])
        with self.assertRaisesRegex(ValueError,'contract'):validate_access_metadata(graph,metadata)
        with self.assertRaisesRegex(ValueError,'contract'):validate_access_metadata(graph,{})
