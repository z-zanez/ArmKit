"""Aligned reverse windows preserve masked reference and snapshot semantics."""
from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Buffer, FunctionBundle, Kernel, Schedule, arange, constant_table, input_tensor, jit, kernel, load, load_block, store_block
from aks import reference_linear
from aks.access_analysis import IndexIncrementAnalysis
from aks.arm import lower_sve, lower_sme
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter, ArmCEmitter, ArmLLVMEmitter
from aks.atomic_memory import _walk
from aks.reference_memory import validate_instruction, validate_program
from aks.source_memory import buffer_input
from test_fp32_stream_policy import TARGET

def preceding():
    return patch.object(reference_linear, 'reverse_window', return_value=False)

def masked_reverse(source: Buffer, mask, offset):
    return load_block(source[::-1], (offset*64,), mask.shape)

def masked_graph(count, width, dtype):
    from aks.ir import Tensor
    mask=input_tensor('mask',(width,),'bool')
    graph=kernel(masked_reverse).trace(buffer_input('source',(count,),dtype),mask,input_tensor('offset',(),'i32'))
    mapped={}
    for node in graph.nodes:
        args=tuple(mapped[a] for a in node.args)
        if node.op=='memory_read':args=(*args[:-2],args[-2]&mask,args[-1])
        mapped[node]=node if args==node.args else Tensor(node.op,node.type,args,node.attrs)
    return Kernel(graph.name,tuple(mapped[n] for n in graph.outputs))

@kernel
def read_panel(view):
    return load_block(view, (0, 0), view.shape)

def reversed_product(a: Buffer, w: Buffer, out: Buffer):
    saved = load_block(w[:, ::-1], (0, 0), w.shape)
    store_block(w, (0, 0), constant_table((0.,)).broadcast_to(w.shape))
    left = load_block(a, (0, 0), a.shape)
    store_block(out, (0, 0), left @ saved)

class ReverseWindowTests(unittest.TestCase):
    def test_congruence_and_signed_wrap(self):
        for lanes in (4, 8, 16, 32, 64):
            for count in (lanes, 3*lanes, 3*lanes+1):
                i = arange(3*lanes+3)
                for start in (-2**31, -2*lanes, 0, lanes, 2**31-lanes):
                    for shift in (0, 1, lanes-1):
                        expression = count-1-(i+start+shift)
                        proof = reference_linear.reverse_window(IndexIncrementAnalysis(), expression, 0, lanes, count)
                        expected = count % lanes == 0 and shift == 0
                        self.assertEqual(proof, expected)
                        if not proof:
                            continue
                        # Model complete groups independently, including inactive tail lanes.
                        for base in range(0, 4*lanes, lanes):
                            values = np.array([(count-1-(base+j+start+shift)+2**31) % 2**32-2**31
                                               for j in range(lanes)], dtype='i8')
                            valid = (values >= 0) & (values < count)
                            if valid.any():
                                self.assertTrue(valid.all())
                                self.assertGreaterEqual(values[0]-lanes+1, 0)
                                self.assertLess(values[0], count)
        expression = 127-arange(65)
        for lanes, count in ((0,128),(True,128),(12,128),(16,0),(16,129),(16,2**31)):
            self.assertFalse(reference_linear.reverse_window(IndexIncrementAnalysis(), expression, 0, lanes, count))
        origin = input_tensor('origin', (), 'i32')
        self.assertFalse(reference_linear.reverse_window(IndexIncrementAnalysis(), expression+origin, 0, 16, 128))
        self.assertTrue(reference_linear.reverse_window(IndexIncrementAnalysis(), expression+origin*64, 0, 16, 128))

    def test_sve_emission_masks_and_validation(self):
        from llvmlite import binding
        for bits in (128,256,512,1024,2048):
            lanes = bits//32
            for dtype in ('f32','i32'):
                for count in (4*lanes,4*lanes+1):
                    graph = masked_graph(count,2*lanes+1,dtype)
                    schedule = Schedule(matrix_engine='sve',tile=(1,lanes,1))
                    target = replace(TARGET,sve_bits=bits)
                    with preceding(): old = lower_sve(graph,schedule,target)
                    new = lower_sve(graph,schedule,target)
                    reads = [i for i in _walk(new.body) if i.op=='reference_vector_read']
                    qualified = count % lanes == 0
                    self.assertFalse(any(i.attrs.get('reverse_window') for i in reads))
                    self.assertEqual(new.workspace_bytes,old.workspace_bytes)
                    validate_program(new)
                    for emitter in (VectorCEmitter,VectorLLVMEmitter):
                        before,after=emitter().emit(old),emitter().emit(new)
                        self.assertEqual(before,after)
                        if emitter is VectorLLVMEmitter:binding.parse_assembly(after).verify()
                    if qualified:
                        ins=next(i for i in reads if i.attrs.get('reverse'))
                        ins.attrs['reverse_window']=True
                        validate_program(new)
                        for key,value in (('reverse',False),('in_bounds',False),('reverse_window',1)):
                            with self.assertRaises(ValueError):
                                validate_instruction(replace(ins,attrs={**ins.attrs,key:value}))
                        with self.assertRaises(ValueError): validate_program(replace(new,sve_bits=None))

    def test_singleton_reshape_keeps_group_alignment(self):
        analysis=IndexIncrementAnalysis()
        origin=input_tensor('origin',(),'i32')
        indices=127-(arange(65)+origin*64)
        for value,axis in ((indices,0),(indices.reshape(1,65),1),(indices.reshape(65,1),0)):
            self.assertTrue(reference_linear.reverse_window(analysis,value,axis,16,128))
        self.assertFalse(reference_linear.reverse_window(analysis,indices.reshape(5,13),1,16,128))

    def test_matrix_panels_and_fallback_source_identity(self):
        from llvmlite import binding
        for bits in (128,256,512):
            lanes=bits//32
            target=replace(TARGET,sve_bits=bits,sme_bits=bits)
            schedule=Schedule(matrix_engine='sme',tile=(lanes,2*lanes,32),workspace_reuse=True)
            for kind in ('aligned','ragged','offset','forward','escaping'):
                n=3*lanes if kind not in ('ragged','offset') else 3*lanes+1
                root=buffer_input('w',(64,n+2 if kind=='offset' else n),'f32')
                view=root[:,1:-1] if kind=='offset' else root
                if kind!='forward':view=view[:,::-1]
                saved=read_panel.trace(view).outputs[0]
                result=input_tensor('a',(2*lanes,64))@saved
                graph=Kernel('reverse_panel',(result,saved) if kind=='escaping' else result)
                with preceding():old=lower_sme(graph,schedule,target)
                new=lower_sme(graph,schedule,target)
                self.assertEqual(new.workspace_bytes,old.workspace_bytes)
                qualified=kind=='aligned'
                reads=[i for i in _walk(new.body) if i.op=='reference_vector_read']
                self.assertEqual(any(i.attrs.get('reverse_window') for i in reads),qualified)
                for emitter in (ArmCEmitter,ArmLLVMEmitter):
                    before,after=emitter().emit(old),emitter().emit(new)
                    if qualified:self.assertNotEqual(before,after)
                    else:self.assertEqual(before,after)
                    if emitter is ArmLLVMEmitter:binding.parse_assembly(after).verify()

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeReverseWindowTests(unittest.TestCase):
    def test_holes_tails_offsets_special_values_and_export(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'reverse-windows'
        compiler=Compiler(cache_dir=root/'cache')
        schedule=Schedule(matrix_engine='sve',tile=(1,16,1))
        for backend in ('c','llvm'):
            for dtype in ('f4','i4'):
                for count in (192,193):
                    with ExitStack() as stack:
                        words=np.resize(np.array([0,0x80000000,0x3f800000,0x7fc12345,0xff800000,1,0x7f800000],dtype='u4'),count)
                        source=guarded_copy(words.view(dtype))
                        mask=np.ones(65,dtype='?');offset=np.array(0,'i4')
                        calls=[];scratch=[];executables=[]
                        for active in (False,True):
                            with ExitStack() as mode:
                                if not active:mode.enter_context(preceding())
                                exe=compiler.build(masked_graph(count,65,'f32' if dtype=='f4' else 'i32'),backend=backend,schedule=schedule)
                            space=guarded_empty((exe.workspace_bytes,),'u1');scratch.append(space)
                            calls.append(exe.prepare(source=source.array,mask=mask,offset=offset,workspace=space.array))
                            executables.append(exe)
                        for off in (-33554432,-1,0,1,2,3,33554431):
                            offset[...]=off
                            for mode in ('full','holes','empty','last'):
                                mask[:]=True
                                if mode=='holes':mask[::3]=False
                                if mode=='empty':mask[:]=False
                                if mode=='last':mask[:-1]=False
                                index=(off*64+np.arange(65,dtype='i8')+2**31)%2**32-2**31
                                valid=mask&(index>=0)&(index<count)
                                expected=np.zeros(65,dtype=dtype)
                                expected[valid]=source.array[::-1][index[valid]]
                                for call in calls:
                                    actual,=call()
                                    np.testing.assert_array_equal(actual.view('u4'),expected.view('u4'))
                                source.check()
                                for space in scratch:space.check()
                        if count==192:
                            from aks import OperatorBundle, export_bundle
                            path=root/f'{backend}-{dtype}';export_bundle(executables[1],path)
                            offset[...]=1;mask[:]=True
                            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('recompiled export')):
                                replay=OperatorBundle(path).load()
                                actual,=replay(source=source.array,mask=mask,offset=offset)
                            np.testing.assert_array_equal(actual.view('u4'),source.array[::-1][64:129].view('u4'))

    def test_matrix_snapshot_before_overwrite(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'reverse-matrices'
        compiler=Compiler(cache_dir=root/'cache');rng=np.random.default_rng(26110721)
        schedule=Schedule(matrix_engine='sme',tile=(16,32,32),workspace_reuse=True,state_rotation=True)
        for backend in ('c','llvm'):
            for n in (96,81):
                with ExitStack() as stack:
                    groups=[];calls=[];executables=[]
                    for active in (False,True):
                        a=guarded_copy(np.zeros((32,65),'f4'));w=guarded_copy(np.zeros((65,n),'f4'))
                        out=guarded_empty((32,n),'f4')
                        fn=stack.enter_context(jit(reversed_product,compiler=compiler,backend=backend,schedule=schedule))
                        with ExitStack() as mode:
                            if not active:mode.enter_context(preceding())
                            exe=fn.compile(a.array,w.array,out.array)
                        space=guarded_empty((exe.workspace_bytes,),'u1')
                        calls.append(stack.enter_context(exe.prepare(a.array,w.array,out.array,workspace=space.array)))
                        groups.append((a,w,out,space));executables.append(exe)
                    for _ in range(3):
                        left=rng.normal(0,.125,(32,65)).astype('f4');weight=rng.normal(0,.125,(65,n)).astype('f4')
                        expected=left.astype('f8')@weight[:,::-1].astype('f8')
                        for call,(a,w,out,space) in zip(calls,groups):
                            a.array[:]=left;w.array[:]=weight;out.array.fill(np.nan);call()
                            np.testing.assert_array_equal(w.array,np.zeros_like(weight))
                            np.testing.assert_array_equal(a.array,left)
                            np.testing.assert_allclose(out.array,expected,rtol=4e-5,atol=4e-6)
                            for g in (a,w,out,space):g.check()
                        np.testing.assert_array_equal(groups[0][2].array.view('u4'),groups[1][2].array.view('u4'))
                    path=executables[1].export(root/f'{backend}-{n}')
                    a,w,out,space=groups[1];w.array[:]=weight
                    with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('recompiled export')):
                        with FunctionBundle(path).load() as replay:replay(a.array,w.array,out.array)
                    np.testing.assert_allclose(out.array,expected,rtol=4e-5,atol=4e-6)
