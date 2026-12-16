import ctypes
import mmap
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.sme_integer import SMEInt8Lowerer, SMEFloat16Lowerer


def kernel_for(m,n,k):
    return Kernel('half_packing',input_tensor('a',(m,k),'f16') @ input_tensor('b',(k,n),'f16'))


class HalfPackingLoweringTests(unittest.TestCase):
    def test_partial_shapes_keep_vector_interior(self):
        for m,n,k in ((15,33,17),(23,47,29),(8,9,2)):
            target=Target('aarch64-linux-gnu',features=('sme','sve','sve2','sme-f16f32'),sme_bits=512,sve_bits=512)
            program=lower_sme(kernel_for(m,n,k),Schedule(matrix_engine='sme'),target)
            c,ir=ArmCEmitter().emit(program),ArmLLVMEmitter().emit(program)
            self.assertIn('vld1q_u16',c)
            self.assertIn('shufflevector <8 x i16>',ir)
            names=re.findall(r'^\s*(%v\d+) =',ir,re.M)
            self.assertEqual(len(names),len(set(names)))

    def test_streaming_lengths_and_tiny_empty_shapes(self):
        for bits in (128,256,512,1024,2048):
            target=Target('aarch64-linux-gnu',features=('sme','sve','sve2','sme-f16f32'),sme_bits=bits,sve_bits=bits)
            for shape in ((1,1,1),(7,9,3),(17,19,0),(0,9,3),(7,0,3)):
                schedule=Schedule(matrix_engine='sme',tile=(bits//32,bits//16,32))
                program=lower_sme(kernel_for(*shape),schedule,target)
                self.assertIn('aks_kernel',ArmCEmitter().emit(program))
                self.assertIn('aks_kernel',ArmLLVMEmitter().emit(program))
        target=Target('aarch64-linux-gnu',features=('sme','sve','sve2','sme-f16f32'),sme_bits=512,sve_bits=512)
        for shape in ((1,16,8),(16,1,8),(1,1,1)):
            kernel=kernel_for(*shape); schedule=Schedule(matrix_engine='sme')
            lowerer=SMEFloat16Lowerer(kernel,schedule,target)
            for operand,axis,base in ((lowerer.kernel.inputs[0],0,0),(lowerer.kernel.inputs[1],1,lowerer.b_base)):
                if operand.shape[axis]!=1: continue
                before=lowerer.counter
                actual=lowerer.pack(operand,axis,base)
                lowerer.counter=before
                expected=SMEInt8Lowerer.pack_scalar(lowerer,operand,axis,base)
                self.assertEqual(actual,expected)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','requires scheduled SME compilation')
class HalfPackingNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(os.environ.get('AKS_TEST_ARTIFACTS',cls.temp.name))/'fp16-packing'
        cls.compiler=Compiler(cache_dir=cls.root)
        cls.target=Target.host(); cls.lanes=cls.target.sme_bits//32
        cls.schedule=Schedule(matrix_engine='sme',tile=(cls.lanes,cls.lanes*4,32))

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check_buffers(self,exe,a,b):
        m,k=a.shape; n=b.shape[1]; groups=(k+1)//2
        acount=(m+self.lanes-1)//self.lanes*groups*self.lanes*2
        bbase=(acount*2+63)//64*64
        expected=np.full(exe.workspace_bytes,165,'u1')
        for values,base in ((a,0),(b.T,bbase)):
            extent=values.shape[0]; panels=(extent+self.lanes-1)//self.lanes
            packed=np.ndarray((panels,groups,self.lanes,2),'f2',buffer=expected,offset=base)
            packed.fill(0)
            for row in range(extent):
                for reduction in range(k): packed[row//self.lanes,reduction//2,row%self.lanes,reduction%2]=values[row,reduction]
        owner=np.full(exe.workspace_bytes+128,165,'u1')
        output=np.full(m*n+32,12345.,'f4')
        exe(a=a,b=b,workspace=owner[64:-64],outputs=(output[16:-16].reshape(m,n),))
        np.testing.assert_array_equal(owner[64:-64],expected)
        np.testing.assert_array_equal(owner[:64],165); np.testing.assert_array_equal(owner[-64:],165)
        np.testing.assert_array_equal(output[:16],12345); np.testing.assert_array_equal(output[-16:],12345)
        np.testing.assert_allclose(output[16:-16].reshape(m,n),a.astype('f4')@b.astype('f4'),rtol=2e-5,atol=2e-5)

    def test_packed_bytes_layouts_mutations_and_guards(self):
        rng=np.random.default_rng(92517)
        for m,n,k in ((1,1,1),(7,9,3),(8,17,2),(15,33,17),(16,31,7),(23,47,29),(31,17,32),(33,65,35)):
            a=rng.normal(size=(m,k)).astype('f2'); b=rng.normal(size=(k,n)).astype('f2')
            aa=np.zeros((m,k*2),'f2'); aa[:,::2]=a
            bb=np.zeros((k,n*2),'f2'); bb[:,::2]=b
            variants=((a,b),(a.T.copy().T,b.T.copy().T),(a[::-1,::-1],b[::-1,::-1]),
                      (np.broadcast_to(a[:1],a.shape),np.broadcast_to(b[:,:1],b.shape)),(aa[:,::2],bb[:,::2]))
            for backend in ('llvm','c'):
                exe=self.compiler.build(kernel_for(m,n,k),backend=backend,schedule=self.schedule)
                for left,right in variants: self.check_buffers(exe,left,right)
                saved_a,saved_b=a.copy(),b.copy()
                a.fill(-0.); b.fill(-2.); self.check_buffers(exe,a,b)
                a[:]=saved_a; b[:]=saved_b

    def test_protected_page_vector_and_copy_boundaries(self):
        if os.environ.get('AKS_HALF_PROTECTED_CHILD')!='1':
            env=dict(os.environ,AKS_HALF_PROTECTED_CHILD='1')
            result=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(Path(__file__).parent),
                '-p','test_fp16_packing.py','-k','test_protected_page_vector_and_copy_boundaries','-v'],
                env=env,text=True,capture_output=True,timeout=180)
            self.root.mkdir(parents=True,exist_ok=True)
            (self.root/'protected-subprocess.log').write_text(result.stdout+result.stderr)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn('Ran 1 test',result.stderr)
            self.assertNotIn('skipped',result.stderr)
            self.assertNotIn('DeprecationWarning',result.stderr)
            return
        for m,n,k in ((7,9,3),(15,33,17),(17,9,4)):
            for backend in ('llvm','c'):
                exe=self.compiler.build(kernel_for(m,n,k),backend=backend,schedule=self.schedule)
                for order in ('C','F'):
                    pid=os.fork()
                    if pid==0:
                        try:
                            regions=[]; arrays=[]; page=mmap.PAGESIZE
                            libc=ctypes.CDLL(None); libc.mprotect.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
                            for shape in ((m,k),(k,n)):
                                region=mmap.mmap(-1,page*2); regions.append(region)
                                base=np.ndarray((page*2,),np.uint8,buffer=region)
                                value=np.ndarray(shape,np.float16,buffer=region,offset=page-int(np.prod(shape))*2,order=order)
                                value.fill(1); arrays.append(value)
                                if libc.mprotect(base.ctypes.data+page,page,0): os._exit(2)
                            np.testing.assert_array_equal(exe(a=arrays[0],b=arrays[1])[0],k)
                            os._exit(0)
                        except BaseException: os._exit(3)
                    self.assertEqual(os.waitpid(pid,0)[1],0)
