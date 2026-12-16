"""Bit reinterpretation preserves affine reads and pure output fusion."""
from contextlib import contextmanager
from pathlib import Path
import os
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel,Schedule,Target,input_tensor,select
from aks.sve_affine_reads import eligible

@contextmanager
def previous_paths():
    import aks.output_fusion as fusion
    def preceding(kernel,schedule):
        return not any(n.op=='bitcast' for n in kernel.nodes) and eligible(kernel,schedule)
    with patch('aks.sve_affine_reads.eligible',preceding), patch.object(fusion,'_POINTWISE',fusion._POINTWISE-{'bitcast'}):
        yield

def graph(shape):
    x=input_tensor('x',(*shape[:-1],shape[-1]+1))
    a,b=x[...,1:],x[...,:-1]
    return Kernel('bitwise_neighborhood',(select(a.bitcast('i32')<0,b,a),
        a.bitcast('i32'),select(b.bitcast('i32')<0,a,b).bitcast('i32')))

class AffineBitcastTests(unittest.TestCase):
    def test_reinterpretation_neighborhood_is_direct_and_scratch_free(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter,VectorLLVMEmitter
        from aks.output_fusion import output_groups
        target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        kernel=graph((7,33));schedule=Schedule(matrix_engine='sve',tile=(1,16,1))
        self.assertTrue(eligible(kernel,schedule))
        shared=kernel.outputs[0].exp()
        self.assertTrue(any(len(g)>1 for g in output_groups((shared+1,shared*2),{})))
        program=lower_sve(kernel,schedule,target)
        self.assertEqual(program.workspace_bytes,0)
        for emitter in (VectorCEmitter,VectorLLVMEmitter):emitter().emit(program)
        import aks.sve_affine_reads as affine
        with previous_paths():self.assertFalse(affine.eligible(kernel,schedule))

    def test_plain_reinterpretation_does_not_create_neighborhood(self):
        x=input_tensor('x',(7,33))
        self.assertFalse(eligible(Kernel('plain_bits',x.bitcast('i32')),Schedule(matrix_engine='sve')))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm worker')
class NativeAffineBitcastTests(unittest.TestCase):
    def test_signed_zero_nan_payloads_tails_and_strided_outputs(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'bits')
        patterns=np.array([0,0x80000000,1,0x80000001,0x3f800000,0xbf800000,
            0x7f800000,0xff800000,0x7fc12345,0xffc23456,0x7f812345,0xff823456],dtype='u4')
        for shape in ((5,19),(3,7,33)):
            kernel=graph(shape)
            raw=np.resize(patterns,np.prod(kernel.inputs[0].shape)).reshape(kernel.inputs[0].shape).view('f4')
            for backend in ('c','llvm'):
                schedule=Schedule(matrix_engine='sve',tile=(1,16,1),output_layout='strided')
                with previous_paths():old=compiler.build(kernel,backend=backend,schedule=schedule)
                exe=compiler.build(kernel,backend=backend,schedule=schedule)
                self.assertEqual(exe.workspace_bytes,0)
                for layout in ('plain','reverse','padded'):
                    x=raw if layout=='plain' else raw[...,::-1] if layout=='reverse' else np.ascontiguousarray(raw.swapaxes(-1,-2)).swapaxes(-1,-2)
                    before=x.view('u4').copy();a,b=x[...,1:],x[...,:-1]
                    expected=(np.where(a.view('i4')<0,b,a),a.view('i4'),np.where(b.view('i4')<0,a,b).view('i4'))
                    outputs=[destination(n.shape,'f4' if n.dtype.value=='f32' else 'i4',layout) for n in kernel.outputs]
                    prior=[np.empty_like(v) for v in expected]
                    oldcall=old.prepare(x=x,outputs=prior)
                    call=exe.prepare(x=x,outputs=[v[1] for v in outputs])
                    for _ in range(2):
                        oldcall();call()
                        for (owner,got,touched),want,original in zip(outputs,expected,prior):
                            np.testing.assert_array_equal(got.view('u4'),want.view('u4'))
                            np.testing.assert_array_equal(got.view('u4'),original.view('u4'))
                            np.testing.assert_array_equal(owner[~touched],93)
                    np.testing.assert_array_equal(x.view('u4'),before)

    def test_signed_unsigned_byte_reinterpretation(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'bytes')
        x=input_tensor('x',(7,37),'i8');a,b=x[:,1:],x[:,:-1]
        kernel=Kernel('byte_bits',(a.bitcast('u8'),b.bitcast('u8').bitcast('i8')))
        values=np.arange(259,dtype='i4').astype('i1').reshape(7,37)
        for backend in ('c','llvm'):
            exe=compiler.build(kernel,backend=backend,schedule=Schedule(matrix_engine='sve',tile=(1,16,1)))
            self.assertEqual(exe.workspace_bytes,0)
            for data in (values,values[:,::-1]):
                outputs=exe.prepare(x=data)()
                np.testing.assert_array_equal(outputs[0],data[:,1:].view('u1'))
                np.testing.assert_array_equal(outputs[1],data[:,:-1])
