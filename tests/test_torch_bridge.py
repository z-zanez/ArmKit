from concurrent.futures import ThreadPoolExecutor
import importlib.util
import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from unittest.mock import patch
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor


HAS_TORCH = importlib.util.find_spec('torch') is not None
_names = itertools.count()


def name():
    return f'aks_test_bridge::op_{next(_names)}'


class RecordingCompiler:
    def __init__(self):
        self.builds, self.calls = [], []
        self.barrier = None
        self.fail = False

    def build(self, kernel, **options):
        self.builds.append((kernel, options))
        compiler = self
        class Executable:
            workspace_bytes = 128

            def __call__(self, *, outputs, workspace, **inputs):
                compiler.calls.append(dict(inputs=inputs,outputs=outputs,workspace=workspace))
                if compiler.barrier is not None:
                    compiler.barrier.wait(timeout=10)
                if compiler.fail:
                    raise RuntimeError('injected native failure')
                for actual, expected in zip(outputs, kernel.interpret(**inputs)):
                    np.copyto(actual, expected)
                return outputs
        executable = Executable()
        executable.kernel = kernel
        return executable


class OptionalTorchTests(unittest.TestCase):
    def test_base_import_does_not_import_torch(self):
        result = subprocess.run([sys.executable, '-c',
            'import sys; import aks; assert "torch" not in sys.modules'],
            capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(HAS_TORCH, 'optional PyTorch dependency is not installed')
class TorchBridgeTests(unittest.TestCase):
    def setUp(self):
        import torch
        from aks.torch import register_kernel
        self.torch, self.register = torch, register_kernel
        self.compiler = RecordingCompiler()

    def make(self, kernel, **options):
        return self.register(name(), kernel, compiler=self.compiler, **options)

    def test_zero_copy_noncontiguous_views_and_fresh_outputs(self):
        torch = self.torch
        x = input_tensor('x', (4, 3))
        op = self.make(Kernel('views', (x*2, x+3)))
        tensor = torch.arange(24, dtype=torch.float32).reshape(3,8)[:,::2].T
        version = tensor._version
        first, second = op(tensor)
        call = self.compiler.calls[-1]
        self.assertEqual(call['inputs']['x'].ctypes.data, tensor.data_ptr())
        self.assertEqual(call['inputs']['x'].strides, tuple(s*4 for s in tensor.stride()))
        self.assertEqual(call['outputs'][0].ctypes.data, first.data_ptr())
        self.assertNotEqual(first.data_ptr(), tensor.data_ptr())
        torch.testing.assert_close(first, tensor*2)
        torch.testing.assert_close(second, tensor+3)
        saved = first.clone()
        op(tensor+1)
        torch.testing.assert_close(first, saved)
        self.assertEqual(tensor._version, version)
        self.assertEqual(len(self.compiler.builds), 1)

    def test_specialization_workspace_reuse_and_precompile(self):
        torch = self.torch
        x = input_tensor('x', ('rows', 3))
        op = self.make(Kernel('specialize', x+1))
        tensor = torch.ones(4,3)
        op.precompile(tensor)
        self.assertEqual(len(self.compiler.calls), 0)
        for _ in range(3): op(tensor)
        self.assertEqual(len(self.compiler.builds), 1)
        self.assertIs(self.compiler.calls[-1]['workspace'], self.compiler.calls[-2]['workspace'])
        op(torch.ones(7,3))
        self.assertEqual(op.cache_info()['specializations'], 2)
        self.assertEqual(op.cache_info()['current_thread_workspace_bytes'], 128)
        uncached = self.make(Kernel('uncached', x+1), workspace_cache_bytes=0)
        uncached(tensor)
        self.assertEqual(uncached.cache_info()['current_thread_workspace_bytes'], 0)

    def test_validation_and_duplicate_registration(self):
        torch = self.torch
        x = input_tensor('x', ('n',3))
        y = input_tensor('y', ('n',3))
        op = self.make(Kernel('validate', x+y))
        for inputs in ((torch.ones(2,3),), (torch.ones(2,3),torch.ones(4,3)),
                       (torch.ones(2,3,dtype=torch.float64),torch.ones(2,3)),
                       (torch.ones(2,3).to_sparse(),torch.ones(2,3))):
            with self.subTest(inputs=inputs), self.assertRaises((ValueError,RuntimeError)):
                op(*inputs)
        with self.assertRaisesRegex(ValueError, 'negative view'):
            op(torch._neg_view(torch.ones(2,3)),torch.ones(2,3))
        with self.assertRaisesRegex(ValueError, 'negative view'):
            op.torch_op([torch._neg_view(torch.ones(2,3)),torch.ones(2,3)])
        fullname = name()
        self.register(fullname, Kernel('once', x+1), compiler=self.compiler)
        with self.assertRaisesRegex(ValueError, 'already registered'):
            self.register(fullname, Kernel('twice', x+2), compiler=self.compiler)
        with self.assertRaisesRegex(ValueError, 'workspace_cache_bytes'):
            self.make(Kernel('invalid',x),workspace_cache_bytes=True)

    def test_fake_and_meta_do_not_compile_or_read_data(self):
        torch = self.torch
        from torch._subclasses.fake_tensor import FakeTensorMode
        x = input_tensor('x', ('n',7))
        op = self.make(Kernel('meta', (x[:,::-2],x.sum(axis=1))))
        with FakeTensorMode():
            a,b = op(torch.empty(5,7))
            self.assertEqual(a.shape,(5,4))
            self.assertEqual(b.shape,(5,))
        a,b = op(torch.empty(9,7,device='meta'))
        self.assertEqual(a.device.type,'meta')
        self.assertEqual(a.shape,(9,4))
        self.assertFalse(self.compiler.builds)

    def test_slice_shape_rules(self):
        from aks.torch import _dimension
        from aks.types import SliceDim, BroadcastDim
        for size in range(8):
            for start in (None,-10,-2,0,2,10):
                for stop in (None,-10,-1,0,3,10):
                    for step in (-3,-1,1,2):
                        dim = SliceDim('n',start,stop,step)
                        self.assertEqual(_dimension(dim,{'n':size}),len(range(*slice(start,stop,step).indices(size))))
        self.assertEqual(_dimension(BroadcastDim(SliceDim('n',None,None,2),1),{'n':5}),3)

    def test_empty_and_integer_outputs(self):
        torch = self.torch
        x = input_tensor('x',('n',),'i8')
        op = self.make(Kernel('bytes',(x+3,x.sum())))
        for tensor in (torch.empty(0,dtype=torch.int8),torch.tensor([126,-128],dtype=torch.int8)):
            y,total = op(tensor)
            self.assertEqual(y.dtype,torch.int8)
            self.assertEqual(total.dtype,torch.int32)
            torch.testing.assert_close(y,tensor+3)
            torch.testing.assert_close(total,tensor.to(torch.int32).sum(dtype=torch.int32))

    def test_autograd_registration_and_saved_tensor_versions(self):
        torch = self.torch
        x = input_tensor('x',(5,))
        op = self.make(Kernel('square',x*x))
        def setup(ctx, inputs, output):
            ctx.save_for_backward(inputs[0][0])
        def backward(ctx, gradients):
            return [gradients[0]*2*ctx.saved_tensors[0]]
        op.register_autograd(backward,setup_context=setup)
        with self.assertRaisesRegex(ValueError,'already registered'):
            op.register_autograd(backward)
        tensor = torch.randn(5,requires_grad=True)
        op(tensor)[0].sum().backward()
        torch.testing.assert_close(tensor.grad,2*tensor.detach())
        tensor = torch.randn(5,requires_grad=True)
        output = op(tensor)[0]
        with torch.no_grad(): tensor.add_(1)
        with self.assertRaisesRegex(RuntimeError,'modified by an inplace operation'):
            output.sum().backward()

    def test_unregistered_autograd_is_not_silent_detach(self):
        torch = self.torch
        x = input_tensor('x',(3,))
        op = self.make(Kernel('no_backward',x+1))
        with self.assertRaisesRegex(RuntimeError,'autograd'):
            op(torch.ones(3,requires_grad=True))[0].sum().backward()

    def test_thread_local_workspace_and_failure_recovery(self):
        torch = self.torch
        x = input_tensor('x',(4,3))
        op = self.make(Kernel('threads',x+1))
        op.precompile(torch.ones(4,3))
        self.compiler.barrier = threading.Barrier(2)
        with ThreadPoolExecutor(2) as executor:
            futures = [executor.submit(op,torch.full((4,3),float(i))) for i in (1,2)]
            for i,future in zip((1,2),futures):
                torch.testing.assert_close(future.result()[0],torch.full((4,3),float(i+1)))
        self.assertIsNot(self.compiler.calls[0]['workspace'],self.compiler.calls[1]['workspace'])
        self.compiler.barrier = None
        self.compiler.fail = True
        with self.assertRaisesRegex(RuntimeError,'injected'):
            op(torch.ones(4,3))
        self.compiler.fail = False
        torch.testing.assert_close(op(torch.ones(4,3))[0],torch.full((4,3),2.))
        with patch('aks.torch.os.getpid',return_value=-1):
            with self.assertRaisesRegex(RuntimeError,'child process'):
                op.precompile(torch.ones(4,3))

    def test_dynamic_graph_and_opcheck(self):
        torch = self.torch
        x = input_tensor('x',('n',3))
        op = self.make(Kernel('graph',x*2+1))
        def backward(ctx, gradients): return [gradients[0]*2]
        op.register_autograd(backward)
        checked = torch.library.opcheck(op.torch_op,( [torch.randn(4,3,requires_grad=True)], ))
        self.assertTrue(all(value == 'SUCCESS' for value in checked.values()),checked)
        graphs = []
        def backend(graph, inputs):
            graphs.append(graph)
            return graph.forward
        compiled = torch.compile(lambda a: op(a)[0]+3, backend=backend,fullgraph=True,dynamic=True)
        for rows in (4,7,9):
            tensor = torch.randn(rows,3)
            torch.testing.assert_close(compiled(tensor),tensor*2+4)
        self.assertEqual(len(graphs),1)


@unittest.skipUnless(HAS_TORCH and os.environ.get('AKS_TORCH_TESTS') == '1', 'requires scheduled Torch/native validation')
class TorchNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from aks.runtime import Compiler
        from aks.torch import register_kernel
        cls.torch, cls.register = torch, staticmethod(register_kernel)
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get('AKS_TEST_ARTIFACTS')
        cls.compiler = Compiler(cache_dir=str(Path(retained)/'torch-bridge') if retained else cls.temporary.name)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def make(self, kernel, backend, schedule, **options):
        return self.register(name(),kernel,compiler=self.compiler,backend=backend,
                             schedule=schedule,target=self.target,**options)

    def test_generated_matmul_views_tails_and_empty(self):
        torch = self.torch
        for backend in ('llvm','c'):
            for engine in ('sve','sme'):
                lanes = (self.target.sve_bits if engine == 'sve' else self.target.sme_bits)//32
                schedule = Schedule(matrix_engine=engine,tile=(4,lanes*3,1),vector_loop='split') if engine=='sve' else Schedule(matrix_engine=engine,tile=(lanes,lanes*2,32))
                a,b = input_tensor('a',('m',13)),input_tensor('b',(13,19))
                op = self.make(Kernel('torch_gemm',a@b),backend,schedule)
                for m in (1,5,17,0):
                    x = torch.randn(m,26)[:,::2]
                    y = torch.randn(19,13).T
                    torch.testing.assert_close(op(x,y)[0],x@y,rtol=3e-5,atol=3e-5)
                self.assertEqual(op.cache_info()['specializations'],4)

    def test_parallel_generated_forward(self):
        torch = self.torch
        from aks.pool import NativePool
        from aks import CpuTopology
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='compact'),compiler=self.compiler) as pool:
            for backend in ('llvm','c'):
                x = input_tensor('x',(17,33))
                schedule = Schedule(matrix_engine='sve',tile=(1,64,1),threads=2,task_policy='static')
                op = self.make(Kernel('torch_parallel',x*2+1),backend,schedule,pool=pool)
                a = torch.randn(17,66)[:,::2]
                torch.testing.assert_close(op(a)[0],a*2+1)
            closed_op = op
        with self.assertRaises(RuntimeError): closed_op(a)

    def test_generated_backward_training_and_aot_graph(self):
        torch = self.torch
        m,k,n = 7,9,5
        a,w,b,g = input_tensor('a',(m,k)),input_tensor('w',(k,n)),input_tensor('b',(n,)),input_tensor('g',(m,n))
        matrix = Schedule(matrix_engine='sme',tile=(16,32,32))
        vector = Schedule(matrix_engine='sve',tile=(1,32,1))
        for backend in ('llvm','c'):
            forward = self.make(Kernel('linear',a@w+b),backend,matrix)
            grad_a = self.make(Kernel('grad_a',g@w.T),backend,matrix)
            grad_w = self.make(Kernel('grad_w',a.T@g),backend,matrix)
            grad_b = self.make(Kernel('grad_b',g.sum(axis=0)),backend,vector)
            def setup(ctx, inputs, output): ctx.save_for_backward(*inputs[0][:2])
            def backward(ctx, gradients):
                x,weight = ctx.saved_tensors
                gradient = gradients[0]
                return [grad_a(gradient,weight)[0],grad_w(x,gradient)[0],grad_b(gradient)[0]]
            forward.register_autograd(backward,setup_context=setup)
            def loss(x,weight,bias,expected): return (forward(x,weight,bias)[0]-expected).square().mean()
            compiled = torch.compile(loss,backend='aot_eager',fullgraph=True)
            x = torch.randn(m,k,requires_grad=True)
            weight = torch.randn(k,n,requires_grad=True)
            bias = torch.randn(n,requires_grad=True)
            expected = torch.randn(m,n)
            xr,wr,br = [t.detach().clone().requires_grad_() for t in (x,weight,bias)]
            for _ in range(4):
                actual_loss = compiled(x,weight,bias,expected)
                reference_loss = (xr@wr+br-expected).square().mean()
                actual_loss.backward(); reference_loss.backward()
                torch.testing.assert_close(actual_loss,reference_loss,rtol=3e-5,atol=3e-5)
                for actual,reference in zip((x,weight,bias),(xr,wr,br)):
                    torch.testing.assert_close(actual.grad,reference.grad,rtol=3e-5,atol=3e-5)
                    with torch.no_grad():
                        actual.add_(actual.grad,alpha=-.01)
                        reference.add_(reference.grad,alpha=-.01)
                    actual.grad = reference.grad = None
            torch.testing.assert_close(weight,wr,rtol=3e-5,atol=3e-5)


if __name__ == '__main__': unittest.main()
