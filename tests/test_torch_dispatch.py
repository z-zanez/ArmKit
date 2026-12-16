from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
import importlib.util
import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, Target, input_tensor, export_bundle, CpuTopology
from aks.runtime import Compiler

_names=itertools.count()
def name(): return f'aks_dispatch_test::op_{next(_names)}'


@unittest.skipUnless(importlib.util.find_spec('torch') and os.environ.get('AKS_TORCH_TESTS')=='1',
                     'requires scheduled Torch/native validation')
class NativeDispatcherTests(unittest.TestCase):
    grad_gate = False
    @classmethod
    def setUpClass(cls):
        import torch
        from aks.torch_native import NativeTorchRuntime
        cls.torch=torch
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(os.environ.get('AKS_TEST_ARTIFACTS',cls.temp.name))/'native-dispatch'
        cls.root.mkdir(parents=True,exist_ok=True)
        cls.compiler=Compiler(cache_dir=cls.root/'cache')
        cls.runtime=NativeTorchRuntime(compiler=cls.compiler)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def make(self,kernel,backend='llvm',pool=None,cache=64<<20):
        from aks.torch import register_kernel
        schedule=Schedule(matrix_engine='sve',tile=(1,Target.host().sve_bits//16,1),
                          threads=1 if pool is None else 2)
        return register_kernel(name(),kernel,compiler=self.compiler,backend=backend,schedule=schedule,
            pool=pool,native_runtime=self.runtime,native_dispatch=True,native_grad_gate=self.grad_gate,workspace_cache_bytes=cache)

    def test_warm_jit_and_aot_bypass_python_preparation(self):
        from aks.torch import register_executable
        torch=self.torch
        x=input_tensor('x',('n',3))
        for backend in ('llvm','c'):
            op=self.make(Kernel('dispatch_symbolic',(x*2,x+1)),backend)
            t=torch.randn(5,6)[:,::2]
            exe=op.precompile(t)
            fixed=register_executable(name(),exe,native_runtime=self.runtime,native_dispatch=True,native_grad_gate=self.grad_gate)
            with patch.object(op,'_native_prepare',side_effect=AssertionError('warm resolution forbidden')), \
                 patch.object(fixed,'_native_prepare',side_effect=AssertionError('AOT resolution forbidden')), \
                 patch.object(op,'_execute',side_effect=AssertionError('Python CPU body forbidden')):
                for call in (op,fixed):
                    first,second=call(t)
                    torch.testing.assert_close(first,t*2); torch.testing.assert_close(second,t+1)
                    other=call(t)[0]
                    self.assertNotEqual(first.data_ptr(),other.data_ptr())
                    with self.assertRaises((ValueError,RuntimeError)): call(t.double())
                    with self.assertRaises((ValueError,RuntimeError)): call(torch._neg_view(t))
            op(torch.randn(7,3))
            self.assertEqual(op.cache_info()['specializations'],2)
            with self.assertRaises((ValueError,RuntimeError)): fixed(torch.randn(7,3))

    def test_sme_tails_and_workspace_bound(self):
        from aks.torch import register_kernel
        torch=self.torch; target=Target.host()
        a,b=input_tensor('a',(15,17)),input_tensor('b',(17,33))
        for backend in ('llvm','c'):
            for limit in (0,64<<20):
                op=register_kernel(name(),Kernel('dispatch_gemm',a@b),compiler=self.compiler,backend=backend,
                    schedule=Schedule(matrix_engine='sme',tile=(target.sme_bits//32,target.sme_bits//16,32)),
                    native_runtime=self.runtime,native_dispatch=True,native_grad_gate=self.grad_gate,workspace_cache_bytes=limit)
                x,y=torch.randn(15,34)[:,::2],torch.randn(33,17).T
                exe=op.precompile(x,y)
                torch.testing.assert_close(op(x,y)[0],x@y,rtol=3e-5,atol=3e-5)
                self.assertEqual(op.cache_info()['current_thread_workspace_bytes'],exe.workspace_bytes if limit else 0)
                with self.assertRaises((ValueError,RuntimeError)): op(x.double(),y)
                torch.testing.assert_close(op(x,y)[0],x@y,rtol=3e-5,atol=3e-5)

    def test_fake_fullgraph_autograd_and_missing_formula(self):
        torch=self.torch
        x=input_tensor('x',('n',3)); op=self.make(Kernel('dispatch_grad',x*2))
        with self.assertRaisesRegex(RuntimeError,'autograd'):
            op(torch.randn(5,3,requires_grad=True))[0].sum().backward()
        op.register_autograd(lambda ctx,gs:[gs[0]*2])
        with self.assertRaises(ValueError): op.register_autograd(lambda ctx,gs:[gs[0]*2])
        before=op.cache_info()['specializations']
        self.assertEqual(op(torch.empty(9,3,device='meta'))[0].shape,(9,3))
        self.assertEqual(op.cache_info()['specializations'],before)
        f=torch.compile(lambda t:op(t)[0].square().sum(),backend='aot_eager',fullgraph=True,dynamic=True)
        for size in (5,8):
            t=torch.randn(size,3,requires_grad=True); f(t).backward()
            torch.testing.assert_close(t.grad,8*t)
        torch.library.opcheck(op.torch_op,([torch.randn(5,3,requires_grad=True)],))

    def test_parallel_views_threads_and_close_waits(self):
        from aks.pool import NativePool
        torch=self.torch; cpus=CpuTopology.host().select(2,policy='compact')
        x=input_tensor('x',(7,9)); kernel=Kernel('dispatch_parallel',x[::-1,::2].T*2)
        for backend in ('llvm','c'):
            with NativePool(2,cpus=cpus,compiler=self.compiler) as pool:
                op=self.make(kernel,backend,pool)
                t=torch.randn(7,18)[:,::2]; op.precompile(t)
                def worker(i):
                    value=t+i
                    for _ in range(5): torch.testing.assert_close(op(value)[0],value.flip(0)[:,::2].T*2)
                with ThreadPoolExecutor(max_workers=3) as workers: list(workers.map(worker,range(3)))
                acquired,proceed=threading.Event(),threading.Event()
                original=pool._acquire_borrow
                def borrow():
                    original(); acquired.set()
                    if not proceed.wait(15): raise RuntimeError('test synchronization timeout')
                with patch.object(pool,'_acquire_borrow',borrow),ThreadPoolExecutor(max_workers=2) as workers:
                    call=workers.submit(op,t)
                    self.assertTrue(acquired.wait(15))
                    closed=workers.submit(pool.close)
                    self.assertFalse(closed.done())
                    proceed.set()
                    torch.testing.assert_close(call.result(30)[0],t.flip(0)[:,::2].T*2)
                    closed.result(30)
                with self.assertRaises(RuntimeError): op(t)

    def test_thread_vector_state_and_fork(self):
        torch=self.torch
        op=self.make(Kernel('dispatch_guard',input_tensor('x',(33,))*2))
        t=torch.randn(33); op(t)
        libc=ctypes.CDLL(None); libc.prctl.argtypes=[ctypes.c_int]+[ctypes.c_ulong]*4
        previous=libc.prctl(51,0,0,0,0)
        try:
            self.assertGreaterEqual(libc.prctl(50,16 if previous&65535 != 16 else 32,0,0,0),0)
            with self.assertRaisesRegex((ValueError,RuntimeError),'vector length'): op(t)
        finally: libc.prctl(50,previous,0,0,0)
        pid=os.fork()
        if pid==0:
            try: op(t)
            except RuntimeError: os._exit(0)
            os._exit(1)
        self.assertEqual(os.waitpid(pid,0)[1],0)

    def test_nested_workspace_lease_and_native_failure(self):
        from aks.pool import NativePool
        from aks.torch import register_executable
        torch=self.torch; target=Target.host()
        a,b=input_tensor('a',(17,9)),input_tensor('b',(9,5))
        kernel=Kernel('dispatch_lifecycle',a@b)
        x,y=torch.randn(17,9),torch.randn(9,5)
        tile=(target.sme_bits//32,target.sme_bits//16,32)
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='compact'),compiler=self.compiler) as pool:
            exe=self.compiler.build(kernel,pool=pool,schedule=Schedule(matrix_engine='sme',tile=tile,threads=2))
            self.assertGreater(exe.workspace_bytes,0)
            op=register_executable(name(),exe,native_runtime=self.runtime,native_dispatch=True,native_grad_gate=self.grad_gate)
            original=pool._acquire_borrow
            nesting=[False]
            def borrow():
                original()
                if not nesting[0]:
                    nesting[0]=True
                    try:
                        self.assertEqual(op.cache_info()['current_thread_workspace_bytes'],0)
                        torch.testing.assert_close(op(x,y)[0],x@y,rtol=3e-5,atol=3e-5)
                    finally: nesting[0]=False
            with patch.object(pool,'_acquire_borrow',borrow):
                torch.testing.assert_close(op(x,y)[0],x@y,rtol=3e-5,atol=3e-5)
            self.assertEqual(op.cache_info()['current_thread_workspace_bytes'],exe.workspace_bytes)
        exe=self.compiler.build(kernel,schedule=Schedule(matrix_engine='sme',tile=tile))
        injected=copy.copy(exe); original_call=exe._call; fail=[True]
        callback_type=ctypes.CFUNCTYPE(ctypes.c_int,*original_call.argtypes)
        @callback_type
        def injected_call(inputs,outputs,strides,workspace):
            return 47 if fail[0] else original_call(inputs,outputs,strides,workspace)
        injected._call=injected_call
        op=register_executable(name(),injected,native_runtime=self.runtime,native_dispatch=True,native_grad_gate=self.grad_gate)
        with self.assertRaisesRegex(RuntimeError,'status=47'): op(x,y)
        self.assertEqual(op.cache_info()['current_thread_workspace_bytes'],exe.workspace_bytes)
        fail[0]=False
        torch.testing.assert_close(op(x,y)[0],x@y,rtol=3e-5,atol=3e-5)

    def test_fresh_process_parallel_aot_no_compiler(self):
        from aks.pool import NativePool
        x=input_tensor('x',(7,9))
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='compact'),compiler=self.compiler) as pool:
            op=self.make(Kernel('export_parallel',x[::-1,::2].T*2),pool=pool)
            exe=op.precompile(self.torch.randn(7,9))
            export_bundle(exe,self.root/'parallel-bundle')
        self.runtime.export(self.root/'runtime')
        script='''import sys,torch
from unittest.mock import patch
from aks import OperatorBundle,CpuTopology
from aks.torch import register_executable
from aks.torch_native import NativeTorchRuntime
with patch('aks.runtime.Compiler.__init__',side_effect=AssertionError('compiler forbidden')), patch('subprocess.run',side_effect=AssertionError('subprocess forbidden')):
    runtime=NativeTorchRuntime.load(sys.argv[1])
    bundle=OperatorBundle(sys.argv[2])
    with bundle.create_pool(cpus=CpuTopology.host().select(2,policy='compact')) as pool:
        op=register_executable('fresh_dispatch::parallel',bundle.load(pool=pool),native_runtime=runtime,native_dispatch=True,native_grad_gate=sys.argv[3]=='1')
        x=torch.randn(7,18)[:,::2]
        torch.testing.assert_close(op(x)[0],x.flip(0)[:,::2].T*2)
    try: op(x)
    except RuntimeError: pass
    else: raise AssertionError('closed pool accepted')
print('NATIVE_DISPATCH_PARALLEL_AOT_PASS')
'''
        result=subprocess.run([sys.executable,'-c',script,str(self.root/'runtime'),str(self.root/'parallel-bundle'),str(int(self.grad_gate))],
            capture_output=True,text=True,timeout=120)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('NATIVE_DISPATCH_PARALLEL_AOT_PASS',result.stdout)
        (self.root/'fresh-process.log').write_text(result.stdout+result.stderr)


if __name__=='__main__': unittest.main()
