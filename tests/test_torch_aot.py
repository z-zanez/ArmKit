import importlib.util
import itertools
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, OperatorBundle, Schedule, Target, export_bundle, input_tensor
from aks.runtime import Compiler, Executable


HAS_TORCH = importlib.util.find_spec('torch') is not None
_names = itertools.count()


def name(): return f'aks_test_aot::op_{next(_names)}'


@unittest.skipUnless(HAS_TORCH, 'optional PyTorch dependency is not installed')
class TorchAOTTests(unittest.TestCase):
    def setUp(self):
        import torch
        from aks.torch import register_executable
        self.torch, self.register = torch, register_executable

    def fixture(self):
        # Metadata-only fixture: execution is replaced by the independent interpreter.
        executable = Executable.__new__(Executable)
        executable._resolver = None
        executable.kernel = Kernel('fixed',input_tensor('x',(3,4))*2)
        executable.workspace_bytes = 64
        return executable

    def test_fixed_registration_has_no_compiler_and_preserves_contracts(self):
        torch = self.torch
        executable = self.fixture()
        def interpret(exe, *, outputs, workspace, **inputs):
            for actual,expected in zip(outputs,exe.kernel.interpret(**inputs)): np.copyto(actual,expected)
        with patch('aks.torch.Compiler',side_effect=AssertionError('compiler forbidden')), \
             patch.object(Executable,'__call__',interpret):
            op = self.register(name(),executable)
            x = torch.randn(4,3).T
            self.assertIs(op.precompile(x),executable)
            self.assertEqual(op.cache_info()['specializations'],1)
            torch.testing.assert_close(op(x)[0],x*2)
            self.assertEqual(op.cache_info()['current_thread_workspace_bytes'],64)
            with self.assertRaises((ValueError,RuntimeError)): op(torch.randn(4,4))
            with self.assertRaises(ValueError): op(torch.ones(3,4,dtype=torch.float64))
            self.assertIsNone(op._compiler)

    def test_fixed_fake_and_autograd(self):
        torch = self.torch
        executable = self.fixture()
        def interpret(exe, *, outputs, workspace, **inputs): np.copyto(outputs[0],inputs['x']*2)
        with patch.object(Executable,'__call__',interpret):
            op = self.register(name(),executable)
            op.register_autograd(lambda ctx, gradients: [gradients[0]*2])
            x = torch.randn(3,4,requires_grad=True)
            op(x)[0].sum().backward()
            torch.testing.assert_close(x.grad,torch.full_like(x,2))
            self.assertEqual(op(torch.empty(3,4,device='meta'))[0].shape,(3,4))

    def test_rejects_invalid_executable_or_symbolic_shape(self):
        with self.assertRaises(TypeError): self.register(name(),object())
        executable = self.fixture()
        executable.kernel = Kernel('symbolic',input_tensor('x',('n',4))*2)
        with self.assertRaisesRegex(ValueError,'concrete'): self.register(name(),executable)
        with self.assertRaisesRegex(ValueError,'workspace_cache_bytes'):
            self.register(name(),self.fixture(),workspace_cache_bytes=-1)


@unittest.skipUnless(HAS_TORCH and os.environ.get('AKS_TORCH_TESTS') == '1', 'requires scheduled Torch/native validation')
class TorchAOTNativeTests(unittest.TestCase):
    def setUp(self):
        import torch
        from aks.torch import register_executable
        self.torch,self.register = torch,register_executable
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        retained = os.environ.get('AKS_TEST_ARTIFACTS')
        self.root = Path(retained)/'torch-aot' if retained else Path(self.temporary.name)
        self.root.mkdir(exist_ok=True,parents=True)
        self.compiler = Compiler(cache_dir=self.root/'cache')

    def test_relocated_serial_bundle_and_runtime_target_guard(self):
        torch = self.torch
        a,b = input_tensor('a',(5,9)),input_tensor('b',(9,7))
        kernel = Kernel('aot_gemm',a@b)
        for backend in ('llvm','c'):
            executable = self.compiler.build(kernel,backend=backend,
                schedule=Schedule(matrix_engine='sme',tile=(16,32,32)))
            directory = export_bundle(executable,self.root/f'serial-{backend}')
            moved = directory.rename(self.root/f'relocated-{backend}')
            with patch('aks.runtime.Compiler.__init__',side_effect=AssertionError('compiler forbidden')), \
                 patch('aks.runtime.Toolchain.discover',side_effect=AssertionError('discovery forbidden')):
                loaded = OperatorBundle(moved).load()
                op = self.register(name(),loaded)
                x,y = torch.randn(5,18)[:,::2],torch.randn(7,9).T
                torch.testing.assert_close(op(x,y)[0],x@y,rtol=3e-5,atol=3e-5)
                self.assertIs(op.precompile(x,y),loaded)
                with self.assertRaises((ValueError,RuntimeError)): op(torch.randn(6,9),y)
                with patch('aks.runtime.Target.host',return_value=Target('aarch64-linux')):
                    with self.assertRaises(ValueError): op(x,y)

    def test_bundle_pool_ownership_and_closed_pool_rejection(self):
        from aks.pool import NativePool
        from aks import CpuTopology
        torch = self.torch
        cpus = CpuTopology.host().select(2,policy='compact')
        x = input_tensor('x',(17,33))
        for backend in ('llvm','c'):
            with NativePool(2,cpus=cpus,compiler=self.compiler) as pool:
                executable = self.compiler.build(Kernel('aot_parallel',x*2+1),backend=backend,pool=pool,
                    schedule=Schedule(matrix_engine='sve',tile=(1,64,1),threads=2,task_policy='static'))
                directory = export_bundle(executable,self.root/f'parallel-{backend}')
            with patch('aks.runtime.Compiler.__init__',side_effect=AssertionError('compiler forbidden')), \
                 patch('aks.runtime.Toolchain.discover',side_effect=AssertionError('discovery forbidden')):
                bundle = OperatorBundle(directory)
                with bundle.create_pool(cpus=cpus) as pool:
                    self.assertIsNone(pool.compiler)
                    op = self.register(name(),bundle.load(pool=pool))
                    tensor = torch.randn(17,66)[:,::2]
                    torch.testing.assert_close(op(tensor)[0],tensor*2+1)
                with self.assertRaises(RuntimeError): op(tensor)


if __name__ == '__main__': unittest.main()
