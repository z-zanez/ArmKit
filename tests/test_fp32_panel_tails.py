"""Compact FP32 panel tails preserve snapshot order and masked boundaries."""
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Buffer, FunctionBundle, Kernel, Schedule, constant_table, input_tensor, jit, load_block, store_block
from aks import fp32_panel_reads
from test_fp32_panel_reads import read_tensor
from test_fp32_stream_policy import TARGET

def overwritten_rhs(a:Buffer,w:Buffer,out:Buffer,count,reverse_columns=False):
    view=w[:,::-1] if reverse_columns else w
    for step in range(count):
        saved=load_block(view,(0,0),view.shape)
        store_block(w,(0,0),constant_table((0.,)).broadcast_to(w.shape))
        left=load_block(a,(0,0),a.shape)
        store_block(out,(0,0),left@saved)

class PanelTailCodegenTests(unittest.TestCase):
    def test_emission_at_vector_lengths_and_equal_size_aligned_path(self):
        from aks.arm import lower_sme
        from aks.arm_codegen import ArmCEmitter,ArmLLVMEmitter
        from llvmlite import binding
        for bits in (128,256,512):
            lanes=bits//32
            target=replace(TARGET,sve_bits=bits,sme_bits=bits)
            schedule=Schedule(matrix_engine='sme',tile=(lanes,2*lanes,32),workspace_reuse=True)
            for n in (2*lanes+1,4*lanes-1,4*lanes):
                read=read_tensor((64,n))
                graph=Kernel('panel_tail',input_tensor('a',(2*lanes,64))@read)
                selected=[];original=fp32_panel_reads.snapshot_offset
                def track(*args):
                    value=original(*args)
                    if value is not None:selected.append(args[1].shape)
                    return value
                with patch.object(fp32_panel_reads,'snapshot_offset',track):
                    current=lower_sme(graph,schedule,target)
                self.assertTrue(selected,(bits,n))
                with patch.object(fp32_panel_reads,'plan',return_value={}):
                    previous=lower_sme(graph,schedule,target)
                self.assertEqual(current.workspace_bytes,previous.workspace_bytes)
                ArmCEmitter().emit(current)
                binding.parse_assembly(ArmLLVMEmitter().emit(current)).verify()
                if n%(2*lanes)==0:
                    offset=fp32_panel_reads.panel_offset
                    def legacy(*args,**kwargs):return offset(*args)
                    with patch.object(fp32_panel_reads,'panel_offset',legacy):
                        old=lower_sme(graph,schedule,target)
                    self.assertEqual(ArmCEmitter().emit(old),ArmCEmitter().emit(current))
                    self.assertEqual(ArmLLVMEmitter().emit(old),ArmLLVMEmitter().emit(current))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativePanelTailTests(unittest.TestCase):
    def test_snapshot_mutation_tails_strides_and_deployment(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'panel-tails'
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(26110652)
        schedule=Schedule(matrix_engine='sme',tile=(16,32,32),workspace_reuse=True,state_rotation=True)
        for backend in ('c','llvm'):
            for n in (33,65,79):
                for reversed_columns in (False,True):
                    with ExitStack() as stack:
                        calls=[];groups=[];executables=[];hits=[]
                        count=np.array(1,'i4')
                        for active in (False,True):
                            a=guarded_copy(np.zeros((32,96),'f4'))
                            weight=guarded_copy(np.zeros((96,n),'f4'))
                            w=weight.array
                            out=guarded_empty((32,n),'f4')
                            fn=stack.enter_context(jit(overwritten_rhs,compiler=compiler,backend=backend,schedule=schedule))
                            original=fp32_panel_reads.snapshot_offset
                            def track(*args):
                                value=original(*args)
                                if value is not None:hits.append(args[1].shape)
                                return value
                            with nullcontext() if active else patch.object(fp32_panel_reads,'plan',return_value={}), \
                                 patch.object(fp32_panel_reads,'snapshot_offset',track):
                                exe=fn.compile(a.array,w,out.array,count,reverse_columns=reversed_columns)
                            workspace=guarded_empty((exe.workspace_bytes,),'u1')
                            calls.append(stack.enter_context(exe.prepare(a.array,w,out.array,count,
                                reverse_columns=reversed_columns,workspace=workspace.array)))
                            groups.append((a,weight,w,out,workspace));executables.append(exe)
                        self.assertTrue(hits,(backend,n,reversed_columns))
                        self.assertEqual(executables[0].workspace_bytes,executables[1].workspace_bytes)
                        for trips in (-1,0,1,2):
                            count[...]=trips
                            left=rng.normal(0,.125,(32,96)).astype('f4')
                            rhs=rng.normal(0,.125,(96,n)).astype('f4')
                            for call,(a,weight,w,out,workspace) in zip(calls,groups):
                                a.array[:]=left;w[:]=rhs;out.array.fill(-17);call()
                                np.testing.assert_array_equal(a.array,left)
                                np.testing.assert_array_equal(w,rhs if trips<=0 else np.zeros_like(rhs))
                                for guard in (a,weight,out,workspace):guard.check()
                            np.testing.assert_array_equal(groups[0][3].array.view('u4'),groups[1][3].array.view('u4'))
                            np.testing.assert_array_equal(groups[0][2],groups[1][2])
                            if trips==1:
                                expected=left.astype('f8')@(rhs[:,::-1] if reversed_columns else rhs).astype('f8')
                                np.testing.assert_allclose(groups[1][3].array,expected,rtol=4e-5,atol=4e-6)
                            elif trips<=0:np.testing.assert_array_equal(groups[1][3].array,-17)
                            else:np.testing.assert_array_equal(groups[1][3].array,0)
                        a,weight,w,out,workspace=groups[1]
                        count[...]=1;w[:]=rhs;calls[1]();expected=out.array.copy()
                        path=executables[1].export(root/f'{backend}-{n}-{reversed_columns}')
                        w[:]=rhs;out.array.fill(np.nan)
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('deployment compiled')):
                            with FunctionBundle(path).load() as deployed:
                                deployed(a.array,w,out.array,count,reverse_columns=reversed_columns)
                        np.testing.assert_array_equal(out.array.view('u4'),expected.view('u4'))
