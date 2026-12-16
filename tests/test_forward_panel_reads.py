"""Forward physical panel snapshots; other matrix paths preserve their code."""
from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from aks import Buffer,FunctionBundle,Kernel,Schedule,constant_table,input_tensor,jit,kernel,load_block,store_block
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter,ArmLLVMEmitter
from aks.atomic_memory import _walk
from aks.source_memory import buffer_input
from aks import reference_linear
from test_fp32_stream_policy import TARGET

original_unit = reference_linear.unit_view

def preceding(lowerer,node,chain,digits,axis,analysis,**kwargs):
    return original_unit(lowerer,node,chain,digits,axis,analysis,snapshot=False)

@kernel
def panel_read(view):
    return load_block(view,(0,0),view.shape)

def sliced_product(a:Buffer,w:Buffer,out:Buffer,reverse=False):
    view=w[:,1:-1]
    if reverse:
        view=view[:,::-1]
    saved=load_block(view,(0,0),view.shape)
    store_block(w,(0,0),constant_table((0.,)).broadcast_to(w.shape))
    left=load_block(a,(0,0),a.shape)
    store_block(out,(0,0),left@saved)

class ForwardPanelTests(unittest.TestCase):
    def test_emission_and_unchanged_fallbacks(self):
        from llvmlite import binding
        for bits in (128,256,512):
            lanes=bits//32;n=2*lanes+1
            target=replace(TARGET,sve_bits=bits,sme_bits=bits)
            schedule=Schedule(matrix_engine='sme',tile=(lanes,2*lanes,32),workspace_reuse=True)
            for kind in ('forward','reverse','escaping','step'):
                root=buffer_input('weight',(64,n+2 if kind!='step' else 2*n),'f32')
                view=root[:,::2] if kind=='step' else root[:,1:-1]
                if kind=='reverse':view=view[:,::-1]
                read=panel_read.trace(view).outputs[0]
                dot=input_tensor('a',(2*lanes,64))@read
                graph=Kernel('panel_unit',(dot,read) if kind=='escaping' else dot)
                with patch.object(reference_linear,'unit_view',preceding):
                    old=lower_sme(graph,schedule,target)
                new=lower_sme(graph,schedule,target)
                self.assertEqual(old.workspace_bytes,new.workspace_bytes)
                old_source=ArmCEmitter().emit(old);new_source=ArmCEmitter().emit(new)
                binding.parse_assembly(ArmLLVMEmitter().emit(new)).verify()
                if kind=='forward':
                    self.assertNotEqual(old_source,new_source)
                    reads=[i for i in _walk(new.body) if i.op=='reference_vector_read']
                    self.assertTrue(any(i.attrs.get('contiguous') for i in reads))
                    self.assertFalse(any(i.attrs.get('reverse') for i in reads))
                else:
                    self.assertEqual(old_source,new_source)
                    self.assertEqual(ArmLLVMEmitter().emit(old),ArmLLVMEmitter().emit(new))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeForwardPanelTests(unittest.TestCase):
    def test_snapshot_overwrite_and_compiler_free_replay(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'forward-panels'
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(26110711)
        schedule=Schedule(matrix_engine='sme',tile=(16,32,32),workspace_reuse=True,state_rotation=True)
        for backend in ('c','llvm'):
            for reverse in (False,True):
                with ExitStack() as stack:
                    groups=[];calls=[];executables=[]
                    for active in (False,True):
                        a=guarded_copy(np.zeros((32,96),'f4'))
                        w=guarded_copy(np.zeros((96,67),'f4'))
                        out=guarded_empty((32,65),'f4')
                        fn=stack.enter_context(jit(sliced_product,compiler=compiler,backend=backend,schedule=schedule))
                        with patch.object(reference_linear,'unit_view',original_unit if active else preceding):
                            exe=fn.compile(a.array,w.array,out.array,reverse=reverse)
                        scratch=guarded_empty((exe.workspace_bytes,),'u1')
                        calls.append(stack.enter_context(exe.prepare(a.array,w.array,out.array,reverse=reverse,workspace=scratch.array)))
                        groups.append((a,w,out,scratch));executables.append(exe)
                    for _ in range(3):
                        left=rng.normal(0,.125,(32,96)).astype('f4')
                        weight=rng.normal(0,.125,(96,67)).astype('f4')
                        expected=left.astype('f8')@(weight[:,1:-1][:,::-1] if reverse else weight[:,1:-1]).astype('f8')
                        for call,(a,w,out,scratch) in zip(calls,groups):
                            a.array[:]=left;w.array[:]=weight;out.array.fill(np.nan);call()
                            np.testing.assert_array_equal(a.array,left)
                            np.testing.assert_array_equal(w.array,np.zeros_like(weight))
                            np.testing.assert_allclose(out.array,expected,rtol=4e-5,atol=4e-6)
                            for g in (a,w,out,scratch):g.check()
                        np.testing.assert_array_equal(groups[0][2].array.view('u4'),groups[1][2].array.view('u4'))
                    expected=groups[1][2].array.copy()
                    path=executables[1].export(root/f'{backend}-{reverse}')
                    a,w,out,scratch=groups[1];w.array[:]=weight;out.array.fill(np.nan)
                    with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('recompiled replay')):
                        with FunctionBundle(path).load() as replay:
                            replay(a.array,w.array,out.array,reverse=reverse)
                    np.testing.assert_array_equal(out.array.view('u4'),expected.view('u4'))
