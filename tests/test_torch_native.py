from concurrent.futures import ThreadPoolExecutor
import ctypes
import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, Target, DType, input_tensor, export_bundle, OperatorBundle
from aks.runtime import Compiler

_names = itertools.count()
def name(): return f'aks_native_test::op_{next(_names)}'


@unittest.skipUnless(importlib.util.find_spec('torch') and os.environ.get('AKS_TORCH_TESTS')=='1',
                     'requires scheduled Torch/native validation')
class NativeTensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from aks.torch_native import NativeTorchRuntime
        cls.torch = torch
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS',cls.temp.name))/'native-tensor'
        cls.root.mkdir(parents=True,exist_ok=True)
        cls.compiler = Compiler(cache_dir=cls.root/'cache')
        cls.runtime = NativeTorchRuntime(compiler=cls.compiler)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def op(self,kernel,backend='llvm',schedule=None,**options):
        from aks.torch import register_executable
        exe = self.compiler.build(kernel,backend=backend,
            schedule=schedule or Schedule(matrix_engine='sve',tile=(1,Target.host().sve_bits//16,1)),**options)
        return register_executable(name(),exe,native_runtime=self.runtime),exe

    def test_gemm_tail_views_fresh_outputs(self):
        torch = self.torch
        for backend in ('llvm','c'):
            for engine in ('sve','sme'):
                a,b = input_tensor('a',(15,17)),input_tensor('b',(17,33))
                target = Target.host()
                tile = (4,target.sve_bits//8,1) if engine=='sve' else (target.sme_bits//32,target.sme_bits//16,32)
                op,_ = self.op(Kernel('gemm',a@b),backend,Schedule(matrix_engine=engine,tile=tile))
                x,y = torch.randn(15,34)[:,::2],torch.randn(33,17).T
                out, = op(x,y)
                torch.testing.assert_close(out,x@y,rtol=3e-5,atol=3e-5)
                other, = op(x,y)
                self.assertNotEqual(out.data_ptr(),other.data_ptr())

    def test_scalar_empty_multiple_outputs_and_integer(self):
        torch = self.torch
        for backend in ('llvm','c'):
            for shape,dt,td in (((),DType.F32,torch.float32),((0,3),DType.F32,torch.float32),
                                ((7,),DType.I32,torch.int32),((5,),DType.BOOL,torch.bool),
                                ((5,),DType.I8,torch.int8),((5,),DType.U8,torch.uint8),
                                ((5,),DType.F64,torch.float64)):
                x = input_tensor('x',shape,dt)
                op,_ = self.op(Kernel('copy',(x,x)),backend,Schedule(matrix_engine='scalar'))
                t = torch.ones(shape,dtype=td)
                out = op(t)
                for item in out: torch.testing.assert_close(item,t)

    def test_contracts_workspace_and_failure_recovery(self):
        torch = self.torch
        x = input_tensor('x',(7,9))
        op,exe = self.op(Kernel('contracts',x*2))
        t = torch.randn(7,9)
        entry = self.runtime.bind(exe)
        workspace = torch.empty(exe.workspace_bytes,dtype=torch.uint8)
        for bad in (torch.randn(7,10),torch.randn(7,9,dtype=torch.float64),torch._neg_view(t),t.to('meta')):
            with self.assertRaises((ValueError,RuntimeError)): entry((bad,),workspace)
        with self.assertRaises(ValueError): entry((),workspace)
        with self.assertRaises(ValueError): entry((t,),t.view(torch.uint8).reshape(-1))
        with self.assertRaises(ValueError): entry((t,),torch.empty(max(8,exe.workspace_bytes+4),dtype=torch.uint8)[1:])
        class Subclass(torch.Tensor): pass
        with self.assertRaises(TypeError): entry((t.as_subclass(Subclass),),workspace)
        torch.testing.assert_close(op(torch.nn.Parameter(t))[0],t*2)
        torch.testing.assert_close(op(t)[0],t*2)

    def test_parallel_views_policies_and_closed_pool(self):
        from aks.pool import NativePool
        from aks import CpuTopology
        torch = self.torch
        cpus = CpuTopology.host().select(2,policy='compact')
        x = input_tensor('x',(7,9))
        t = torch.randn(7,18)[:,::2]
        kernel = Kernel('parallel_views',(x[::-1,::2].T*2,x[::-1,::2].T+1))
        expected = t.flip(0)[:,::2].T
        for backend in ('llvm','c'):
            for policy in ('static','dynamic','caller'):
                with NativePool(2,cpus=cpus,compiler=self.compiler) as pool:
                    op,_ = self.op(kernel,backend,Schedule(matrix_engine='sve',tile=(1,Target.host().sve_bits//16,1),threads=2,task_rows=2,
                                                          task_policy=policy),pool=pool)
                    a,b = op(t)
                    torch.testing.assert_close(a,expected*2)
                    torch.testing.assert_close(b,expected+1)
                with self.assertRaises(RuntimeError): op(t)

    def test_threads_symbolic_fake_autograd_fullgraph(self):
        from aks.torch import register_kernel
        torch = self.torch
        x = input_tensor('x',('n',3))
        op = register_kernel(name(),Kernel('symbolic',x*2),compiler=self.compiler,
                             native_runtime=self.runtime,schedule=Schedule(matrix_engine='sve',tile=(1,Target.host().sve_bits//16,1)))
        op.register_autograd(lambda ctx,gradients:[gradients[0]*2])
        for size in (4,9):
            t = torch.randn(size,3,requires_grad=True)
            op(t)[0].sum().backward()
            torch.testing.assert_close(t.grad,torch.full_like(t,2))
        self.assertEqual(op(torch.empty(4,3,device='meta'))[0].shape,(4,3))
        compiled = torch.compile(lambda t:op(t)[0].square().sum(),backend='aot_eager',fullgraph=True)
        t = torch.randn(4,3,requires_grad=True)
        compiled(t).backward()
        torch.testing.assert_close(t.grad,t*8)
        def worker(seed):
            t = torch.full((4,3),float(seed))
            for _ in range(8): torch.testing.assert_close(op(t)[0],t*2)
        with ThreadPoolExecutor(max_workers=3) as pool: list(pool.map(worker,range(3)))

    def test_vector_length_rechecked_and_fork_rejected(self):
        torch = self.torch
        x = input_tensor('x',(33,))
        op,_ = self.op(Kernel('vector_guard',x*2))
        t = torch.randn(33)
        op(t)
        libc = ctypes.CDLL(None)
        libc.prctl.argtypes = [ctypes.c_int]+[ctypes.c_ulong]*4
        old = libc.prctl(51,0,0,0,0)
        try:
            changed = libc.prctl(50,16 if (old&65535)!=16 else 32,0,0,0)
            self.assertGreaterEqual(changed,0)
            with self.assertRaisesRegex(ValueError,'vector length'): op(t)
        finally: libc.prctl(50,old,0,0,0)
        pid = os.fork()
        if pid == 0:
            try: op(t)
            except RuntimeError: os._exit(0)
            os._exit(1)
        self.assertEqual(os.waitpid(pid,0)[1],0)

    def test_export_fresh_process_no_compiler_and_corruption(self):
        from aks.torch_native import NativeTorchRuntime
        x = input_tensor('x',(7,9))
        _,exe = self.op(Kernel('exported',x*2))
        export_bundle(exe,self.root/'bundle')
        self.runtime.export(self.root/'runtime')
        script = '''import sys, torch
from unittest.mock import patch
from aks import OperatorBundle
from aks.torch import register_executable
from aks.torch_native import NativeTorchRuntime
with patch('aks.runtime.Compiler.__init__',side_effect=AssertionError('compiler forbidden')), patch('subprocess.run',side_effect=AssertionError('subprocess forbidden')):
    runtime=NativeTorchRuntime.load(sys.argv[1])
    exe=OperatorBundle(sys.argv[2]).load()
    op=register_executable('aks_fresh::loaded',exe,native_runtime=runtime)
    x=torch.randn(9,7).T
    torch.testing.assert_close(op(x)[0],x*2)
print('NATIVE_TENSOR_AOT_PASS')
'''
        result = subprocess.run([sys.executable,'-c',script,str(self.root/'runtime'),str(self.root/'bundle')],
                                capture_output=True,text=True,timeout=120)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('NATIVE_TENSOR_AOT_PASS',result.stdout)
        (self.root/'fresh-process.log').write_text(result.stdout+result.stderr)
        manifest = self.root/'runtime/artifact.json'
        saved = manifest.read_text()
        try:
            altered = json.loads(saved); altered['sha256']='0'*64
            manifest.write_text(json.dumps(altered))
            with self.assertRaises(ValueError): NativeTorchRuntime.load(manifest.parent)
        finally: manifest.write_text(saved)


if __name__ == '__main__': unittest.main()
