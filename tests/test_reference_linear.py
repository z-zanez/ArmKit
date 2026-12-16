"""Physical unit-stride reference views preserve masks, bits and failures."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel,Schedule,arange,input_tensor,load,load_block,kernel
from aks.ir import Tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter,VectorLLVMEmitter
from aks.atomic_memory import _walk,ATOMIC_ALIGNMENT_STATUS
from aks.reference_memory import validate_instruction
from aks.source_memory import buffer_input
from test_auto_schedule import TARGET

@kernel
def read_view(view,row,column,holes=False):
    rows=row+arange(3).reshape(3,1)
    columns=column+arange(37).reshape(1,37)
    index=(0*view.extent(0)+rows)*view.extent(1)+columns
    mask=(rows>=0)&(rows<view.extent(0))&(columns>=0)&(columns<view.extent(1))
    if holes:
        mask=mask & (arange(37)%3!=0)
    return load(view,index,mask=mask)

@kernel
def read_block(view,row,column):
    return load_block(view,(row,column),(3,37))

def graph(dtype='f32',kind='reverse',holes=False):
    root=buffer_input('buffer',(5,81),dtype)
    view={'reverse':lambda:root[:,::-1], 'both':lambda:root[::-1,::-1],
          'forward':lambda:root.T.T, 'step':lambda:root[:,::2],
          'barrier':lambda:root.T.reshape(5,81), 'plain':lambda:root}[kind]()
    row,column=input_tensor('row',(),'i32'),input_tensor('column',(),'i32')
    source=read_block.trace(view,row,column)
    if not holes:
        return source
    # Add a non-prefix predicate to the standard block-read IR.
    mapped={}
    for node in source.nodes:
        args=tuple(mapped[a] for a in node.args)
        if node.op=='memory_read':
            args=(*args[:-2],args[-2] & (arange(37)%3).ne(0),args[-1])
        mapped[node]=node if args==node.args else Tensor(node.op,node.type,args,node.attrs)
    return Kernel(source.name,tuple(mapped[n] for n in source.outputs))

class LinearReferenceTests(unittest.TestCase):
    def test_mixed_matrix_preparation_keeps_preceding_rule(self):
        from types import SimpleNamespace
        from aks.reference_linear import unit_view
        self.assertIsNone(unit_view(SimpleNamespace(matrix_schedule=object()),
                                    None,None,None,None,None))

    def test_explicit_effect_wrapped_indices_keep_existing_fallback(self):
        view=buffer_input('buffer',(5,81),'f32')[:,::-1]
        source=read_view.trace(view,input_tensor('row',(),'i32'),input_tensor('column',(),'i32'),True)
        schedule=Schedule(matrix_engine='sve',tile=(1,16,1))
        with patch('aks.reference_linear.unit_view',return_value=None):old=lower_sve(source,schedule,TARGET)
        new=lower_sve(source,schedule,TARGET)
        self.assertEqual(VectorCEmitter().emit(old),VectorCEmitter().emit(new))
        self.assertFalse(any(i.attrs.get('reverse') for i in _walk(new.body)))

    def test_source_selection_and_unmodified_controls(self):
        from llvmlite import binding
        for bits in (128,256,512):
            for dtype in ('f32','i32'):
                for kind in ('reverse','both','forward','step','barrier','plain'):
                    source=graph(dtype,kind,True)
                    schedule=Schedule(matrix_engine='sve',tile=(1,bits//32,1))
                    target=replace(TARGET,sve_bits=bits)
                    with patch('aks.reference_linear.unit_view',return_value=None):old=lower_sve(source,schedule,target)
                    new=lower_sve(source,schedule,target)
                    reads=[i for i in _walk(new.body) if i.op=='reference_vector_read']
                    self.assertTrue(reads)
                    self.assertEqual(old.workspace_bytes,new.workspace_bytes)
                    if kind in ('reverse','both'):
                        self.assertTrue(all(i.attrs.get('reverse') for i in reads))
                        self.assertIn('svrev_b32',VectorCEmitter().emit(new))
                    elif kind=='forward':
                        self.assertTrue(all(i.attrs.get('contiguous') for i in reads))
                    else:
                        self.assertEqual(VectorCEmitter().emit(old),VectorCEmitter().emit(new))
                    binding.parse_assembly(VectorLLVMEmitter().emit(new)).verify()

    def test_reverse_contract_rejects_unsupported_storage_and_writes(self):
        p=lower_sve(graph(),Schedule(matrix_engine='sve',tile=(1,16,1)),TARGET)
        read=next(i for i in _walk(p.body) if i.attrs.get('reverse'))
        validate_instruction(read)
        for attrs in (dict(read.attrs,reverse=1),dict(read.attrs,origin_in_bounds=True),
                      dict(read.attrs,storage='bf16'),dict(read.attrs,contiguous=False)):
            with self.assertRaises(ValueError):validate_instruction(replace(read,attrs=attrs))
        with self.assertRaises(ValueError):validate_instruction(replace(read,op='reference_vector_write',result=None))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled LX2 required')
class NativeLinearReferenceTests(unittest.TestCase):
    def test_bits_masks_guards_status_and_compiler_free_export(self):
        from aks import OperatorBundle,export_bundle
        from aks.runtime import Compiler
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'linear-reference'
        compiler=Compiler(cache_dir=root/'cache');rng=np.random.default_rng(26110698)
        for backend in ('c','llvm'):
            for dtype in ('f32','i32'):
                for kind in ('reverse','both','forward'):
                    source=graph(dtype,kind,True)
                    schedule=Schedule(matrix_engine='sve',tile=(1,16,1))
                    with patch('aks.reference_linear.unit_view',return_value=None):
                        old=compiler.build(source,backend=backend,schedule=schedule)
                    new=compiler.build(source,backend=backend,schedule=schedule)
                    location=root/(backend+'-'+dtype+'-'+kind);export_bundle(new,location)
                    with patch.object(Compiler,'build',side_effect=AssertionError('AOT rebuild')):
                        replay=OperatorBundle(location).load()
                    bits=rng.integers(0,2**32,(5,81),dtype='u4')
                    data=bits.view('f4' if dtype=='f32' else 'i4')
                    scratch=np.full(new.workspace_bytes+128,165,'u1')
                    row=np.array(0,'i4');column=np.array(0,'i4')
                    for r,c in ((-1,-2),(0,0),(2,13),(4,22),(0,64),(0,80),(7,99)):
                        row[...]=r;column[...]=c
                        expected=source.interpret(buffer=data,row=row,column=column)[0]
                        for entry in (old,new,replay):
                            got,=entry(buffer=data,row=row,column=column,workspace=scratch[64:-64])
                            np.testing.assert_array_equal(got.view('u4'),expected.view('u4'))
                            np.testing.assert_array_equal(scratch[:64],165)
                            np.testing.assert_array_equal(scratch[-64:],165)
                    for entry in (old,new,replay):
                        call=entry.prepare(buffer=data,row=row,column=column)
                        slot=next(i for i,n in enumerate(source.inputs) if n.attr('name')=='buffer')
                        pointer=call._inputs[slot];call._inputs[slot]=None
                        try:
                            row[...]=99;column[...]=0
                            self.assertEqual(entry._call(call._inputs,call._outputs,call._strides,call._workspace_pointer),0)
                            row[...]=0
                            self.assertEqual(entry._call(call._inputs,call._outputs,call._strides,call._workspace_pointer),ATOMIC_ALIGNMENT_STATUS)
                        finally:call._inputs[slot]=pointer
