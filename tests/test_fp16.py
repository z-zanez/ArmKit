import ctypes
import importlib.util
import mmap
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, export_bundle, OperatorBundle, CpuTopology
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower

HALF_TARGET = Target('aarch64-linux-gnu',features=('sme','sve','sve2','sme-f16f32'),sve_bits=512,sme_bits=512)


class HalfLoweringTests(unittest.TestCase):
    def test_scalar_rounding_and_accumulators(self):
        x = input_tensor('x',(3,5),'f16')
        kernel = Kernel('half_scalar',((x*2+1).sqrt(),x.sum(1),x@x.T,x.cast('f64')))
        self.assertEqual([n.dtype.value for n in kernel.outputs],['f16','f32','f32','f64'])
        c,ir = CEmitter().emit(lower(kernel)),LLVMEmitter().emit(lower(kernel))
        self.assertIn('_Float16',c)
        self.assertIn('fpext half',ir)
        self.assertIn('fptrunc float',ir)
        self.assertIn('to double',ir)
        values = np.array([[2048,1,-2048,0,0]]*3,np.float16)
        np.testing.assert_array_equal(Kernel('sum',x.sum(1)).interpret(x=values)[0],1)

    def test_sme_independent_emitters_and_vector_packing(self):
        a,b = input_tensor('a',(32,20),'f16'),input_tensor('b',(20,48),'f16')
        program = lower_sme(Kernel('half',a@b),Schedule(matrix_engine='sme'),HALF_TARGET)
        c,ir = ArmCEmitter().emit(program),ArmLLVMEmitter().emit(program)
        self.assertIn('svmopa_za32_f16_m',c)
        self.assertIn('vld1q_u16',c)
        self.assertIn('llvm.aarch64.sme.mopa.wide.nxv8f16',ir)
        self.assertIn('shufflevector <8 x i16>',ir)
        for text in (c,ir):
            self.assertNotIn('cblas',text)
            self.assertNotIn('smopa',text)
        self.assertEqual(program.workspace_bytes,3200)

    def test_capability_and_schedule_rejection(self):
        a = input_tensor('a',(16,16),'f16')
        kernel = Kernel('half',a@a)
        missing = Target('aarch64-linux-gnu',features=('sme','sve','sve2'),sme_bits=512,sve_bits=512)
        with self.assertRaisesRegex(ValueError,'sme-f16f32'):
            lower_sme(kernel,Schedule(matrix_engine='sme'),missing)
        with self.assertRaises(ValueError):
            lower_sme(kernel,Schedule(matrix_engine='sme',tile=(16,32,3)),HALF_TARGET)
        with self.assertRaises(NotImplementedError):
            lower_sme(Kernel('narrow',(a@a).cast('f16')),Schedule(matrix_engine='sme'),HALF_TARGET)
        self.assertIn('uint16_t', CEmitter().emit(lower(Kernel('bf16',input_tensor('x',(1,),'bf16')))))

    def test_half_reference_rounds_each_node(self):
        x = input_tensor('x',(4,),'f16')
        values = np.array([2048,-2048,1,-1],np.float16)
        actual = Kernel('rounded',(x+1)-x).interpret(x=values)[0]
        expected = ((values.astype(np.float32)+1).astype(np.float16).astype(np.float32)-values).astype(np.float16)
        np.testing.assert_array_equal(actual,expected)
        self.assertEqual(LLVMEmitter().literal(-0.,'f16'),'0xH8000')


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','requires scheduled native compilation')
class HalfNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(os.environ.get('AKS_TEST_ARTIFACTS',cls.temp.name))/'fp16'
        cls.compiler=Compiler(cache_dir=cls.root)
        cls.rng=np.random.default_rng(92516)
        cls.target=Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check(self,kernel,arrays,*,sme=False,tiles=2,kblock=32):
        reference=kernel.interpret(**arrays)
        schedule=Schedule(matrix_engine='sme',tile=(self.target.sme_bits//32,self.target.sme_bits//32*tiles,kblock)) if sme else Schedule()
        results=[]
        for backend in ('llvm','c'):
            exe=self.compiler.build(kernel.bind(arrays),backend=backend,schedule=schedule)
            actual=exe(**arrays)
            for got,want in zip(actual,reference):
                self.assertEqual(got.dtype,want.dtype)
                np.testing.assert_allclose(got,want,rtol=1e-3 if got.dtype==np.float16 else 2e-5,atol=2e-5,equal_nan=True)
            results.append(exe)
        return results

    def test_all_half_encodings_and_conversion_ties(self):
        values=np.arange(65536,dtype=np.uint16).view(np.float16)
        x=input_tensor('x',values.shape,'f16')
        for exe in self.check(Kernel('all_half',(x.cast('f32'),x.cast('f64'),x.cast('f32').cast('f16'))),{'x':values}):
            result=exe(x=values)[2]
            mask=~np.isnan(values)
            np.testing.assert_array_equal(result.view(np.uint16)[mask],values.view(np.uint16)[mask])
        numbers=np.array([0.,2**-25,1+2**-11,65520.,-65520.,np.inf,-np.inf,np.nan],np.float64)
        values=np.concatenate((numbers,np.nextafter(numbers,-np.inf),np.nextafter(numbers,np.inf)))
        with np.errstate(over='ignore',invalid='ignore'):
            self.check(Kernel('ties',input_tensor('x',values.shape,'f64').cast('f16')),{'x':values})

    def test_scalar_math_views_reductions_and_casts(self):
        values=np.linspace(.125,3,90,dtype=np.float16).reshape(5,18)[:,::-2]
        x=input_tensor('x',values.shape,'f16')
        kernel=Kernel('half_math',((x*2+1).sqrt(),x.exp(),x.log(),x.tanh(),abs(x),x.sum(0),x.max(1),x.min(0),x.T,
                                 x.cast('i8',rounding='nearest_even',saturate=True),x.cast('bool')))
        self.check(kernel,{'x':values})
        special=np.array([[0.,-0.,np.nan],[0.,-0.,1.]],np.float16)
        x=input_tensor('x',special.shape,'f16')
        self.check(Kernel('extrema',(x.max(0),x.min(0),x/2)),{'x':special})

    def test_scalar_gather_scatter_and_empty(self):
        x=input_tensor('x',(9,),'f16'); i=input_tensor('i',(5,),'i32')
        kernel=Kernel('half_index',(x.gather(i,other=-1),x.scatter(i,1.,reduction='add')))
        self.check(kernel,{'x':np.arange(9,dtype=np.float16),'i':np.array([0,0,8,-1,20],np.int32)})
        for shape in ((0,3),()):
            x=input_tensor('x',shape,'f16')
            self.check(Kernel('half_empty',x+1),{'x':np.zeros(shape,np.float16)})

    def test_sme_shapes_and_fp32_epilogue(self):
        for m,n,k in ((1,1,1),(7,3,2),(15,17,3),(16,32,4),(17,19,5),(33,65,35),(17,19,0),(0,19,3),(17,0,3)):
            a,b=input_tensor('a',(m,k),'f16'),input_tensor('b',(k,n),'f16')
            bias=input_tensor('bias',(n,))
            self.check(Kernel('half_tails',(a@b+bias).relu()),
                {'a':self.rng.normal(size=(m,k)).astype('f2'),'b':self.rng.normal(size=(k,n)).astype('f2'),
                 'bias':self.rng.normal(size=n).astype('f4')},sme=True)

    def test_sme_layouts_and_all_za_tiles(self):
        m,n,k=32,48,20
        a,b=input_tensor('a',(m,k),'f16'),input_tensor('b',(k,n),'f16')
        x,y=self.rng.normal(size=(m,k)).astype('f2'),self.rng.normal(size=(k,n)).astype('f2')
        variants=((x,y),(x.T.copy().T,y),(x,y.T.copy().T),(x[::-1,::-1],y[::-1,::-1]),
                  (np.broadcast_to(x[:1],x.shape),y))
        for columns in (1,2,3,4):
            for left,right in variants:
                self.check(Kernel('half_layout',a@b),{'a':left,'b':right},sme=True,tiles=columns,kblock=6)

    def test_workspace_and_input_mutation_guards(self):
        a,b=input_tensor('a',(17,5),'f16'),input_tensor('b',(5,19),'f16')
        x,y=np.ones((17,5),'f2'),np.ones((5,19),'f2')
        for exe in self.check(Kernel('half_workspace',a@b),{'a':x,'b':y},sme=True):
            owner=np.full(exe.workspace_bytes+128,165,'u1')
            result=np.full(17*19+32,12345.,'f4'); output=result[16:-16].reshape(17,19)
            for value in (-2.,0.,3.):
                x.fill(value)
                exe(a=x,b=y,outputs=(output,),workspace=owner[64:-64])
                np.testing.assert_array_equal(output,5*value)
                np.testing.assert_array_equal(owner[:64],165); np.testing.assert_array_equal(owner[-64:],165)
                np.testing.assert_array_equal(result[:16],12345); np.testing.assert_array_equal(result[-16:],12345)
            with self.assertRaises(TypeError): exe(a=x.astype('f4'),b=y)
            with self.assertRaises(ValueError): exe(a=x,b=y,workspace=owner[:exe.workspace_bytes-1])

    def test_protected_page_tails(self):
        if os.environ.get('AKS_HALF_ORIGINAL_PROTECTED_CHILD') != '1':
            result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(Path(__file__).parent),
                '-p', 'test_fp16.py', '-k', 'test_protected_page_tails', '-v'],
                env=dict(os.environ, AKS_HALF_ORIGINAL_PROTECTED_CHILD='1'),
                text=True, capture_output=True, timeout=180)
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root/'protected-subprocess.log').write_text(result.stdout+result.stderr)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertIn('Ran 1 test', result.stderr)
            self.assertNotIn('skipped', result.stderr)
            self.assertNotIn('DeprecationWarning', result.stderr)
            return
        a,b=input_tensor('a',(3,5),'f16'),input_tensor('b',(5,7),'f16')
        for exe in self.check(Kernel('half_protected',a@b),{'a':np.ones((3,5),'f2'),'b':np.ones((5,7),'f2')},sme=True):
            pid=os.fork()
            if pid==0:
                try:
                    regions=[]; arrays=[]; page=mmap.PAGESIZE
                    libc=ctypes.CDLL(None); libc.mprotect.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
                    for shape in ((3,5),(5,7)):
                        region=mmap.mmap(-1,page*2); regions.append(region)
                        base=np.ndarray((page*2,),np.uint8,buffer=region)
                        value=np.ndarray(shape,np.float16,buffer=region,offset=page-int(np.prod(shape))*2)
                        value.fill(1); arrays.append(value)
                        if libc.mprotect(base.ctypes.data+page,page,0): os._exit(2)
                    np.testing.assert_array_equal(exe(a=arrays[0],b=arrays[1])[0],5)
                    os._exit(0)
                except BaseException: os._exit(3)
            self.assertEqual(os.waitpid(pid,0)[1],0)

    def test_parallel_aot_and_native_instruction(self):
        from aks.pool import NativePool
        a,b=input_tensor('a',(33,17),'f16'),input_tensor('b',(17,35),'f16')
        x,y=self.rng.normal(size=(33,17)).astype('f2'),self.rng.normal(size=(17,35)).astype('f2')
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='compact'),compiler=self.compiler) as pool:
            for backend in ('llvm','c'):
                exe=self.compiler.build(Kernel('half_parallel',a@b),backend=backend,pool=pool,
                    schedule=Schedule(matrix_engine='sme',tile=(self.target.sme_bits//32,self.target.sme_bits//16,32),threads=2))
                np.testing.assert_allclose(exe(a=x,b=y)[0],x.astype('f4')@y.astype('f4'),rtol=2e-5,atol=2e-5)
                path=self.root/('bundle-'+backend); export_bundle(exe,path)
                loaded=OperatorBundle(path).load(pool=pool)
                np.testing.assert_allclose(loaded(a=x,b=y)[0],x.astype('f4')@y.astype('f4'),rtol=2e-5,atol=2e-5)
        serial=self.compiler.build(Kernel('half_instruction',a@b),schedule=Schedule(matrix_engine='sme'))
        objdump=Path(self.compiler.identity['compiler']).with_name('llvm-objdump')
        dump=subprocess.run([str(objdump),'-d',str(serial.library)],text=True,capture_output=True,check=True).stdout
        self.assertRegex(dump,r'fmopa\s+za\d+\.s,.*z\d+\.h')
        (self.root/'half-disassembly.txt').write_text(dump)


@unittest.skipUnless(importlib.util.find_spec('torch') and os.environ.get('AKS_TORCH_TESTS')=='1',
                     'requires scheduled Torch validation')
class HalfTorchTests(unittest.TestCase):
    def test_generated_half_forward_and_fp32_gradient(self):
        import torch
        from aks.runtime import Compiler
        from aks.torch import register_kernel
        from aks.torch_native import NativeTorchRuntime
        with tempfile.TemporaryDirectory() as temp:
            compiler=Compiler(cache_dir=Path(os.environ.get('AKS_TEST_ARTIFACTS',temp))/'fp16-torch')
            runtime=NativeTorchRuntime(compiler=compiler); target=Target.host()
            a,b=input_tensor('a',('m','k'),'f16'),input_tensor('b',('k','n'),'f16')
            for backend in ('llvm','c'):
                op=register_kernel('aks_half_test::'+backend,Kernel('half_torch',a@b),compiler=compiler,backend=backend,
                    schedule=Schedule(matrix_engine='sme',tile=(target.sme_bits//32,target.sme_bits//16,32)),
                    native_runtime=runtime,native_dispatch=True,native_grad_gate=True)
                def setup(ctx,inputs,output): ctx.save_for_backward(*inputs[0])
                def backward(ctx,gs):
                    x,y=ctx.saved_tensors
                    return [(gs[0]@y.float().T).half(),(x.float().T@gs[0]).half()]
                op.register_autograd(backward,setup_context=setup)
                for compiled in (False,True):
                    call=torch.compile(lambda x,y:op(x,y)[0],backend='aot_eager',fullgraph=True) if compiled else lambda x,y:op(x,y)[0]
                    x=torch.randn(7,5,dtype=torch.float16,requires_grad=True)
                    y=torch.randn(5,9,dtype=torch.float16,requires_grad=True)
                    result=call(x,y); reference=x.float()@y.float()
                    torch.testing.assert_close(result,reference,rtol=2e-5,atol=2e-5)
                    gradients=torch.autograd.grad(result.sum(),(x,y))
                    expected=torch.autograd.grad(reference.sum(),(x,y))
                    for got,want in zip(gradients,expected): torch.testing.assert_close(got,want)


if __name__=='__main__': unittest.main()
