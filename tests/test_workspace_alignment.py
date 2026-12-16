import gc
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from aks import Kernel, for_loop, input_tensor
from aks.runtime import Executable


class WorkspaceAlignmentTests(unittest.TestCase):
    def executable(self, size):
        x = input_tensor('x',(8,))
        return SimpleNamespace(kernel=Kernel('scratch_alignment',x+1),workspace_bytes=size,
            metadata={'metadata':{'schedule':{}}},_check_target=lambda:None)

    def test_default_size_alignment_and_ownership(self):
        inputs = {'x':np.zeros(8,'f4')}
        kept = []
        for size in (0,1,3,4,17,63,64,65,133952):
            for _ in range(8):
                _,_,scratch = Executable._prepare_buffers(self.executable(size),inputs,None,None)
                if size:
                    self.assertEqual(scratch.ctypes.data%64,0)
                else:
                    self.assertTrue(scratch.flags.owndata)
                self.assertEqual(scratch.dtype,np.dtype('f4'))
                self.assertEqual(scratch.nbytes,((size+3)//4)*4)
                self.assertTrue(scratch.flags.c_contiguous and scratch.flags.writeable)
                scratch.fill(size)
                kept.append((size,scratch))
        gc.collect()
        for size,scratch in kept:
            np.testing.assert_array_equal(scratch,size)

    def test_caller_workspace_keeps_existing_contract(self):
        from aks.testing import guarded_empty
        owner = guarded_empty((128,),'u1')
        supplied = owner.array[4:68]
        self.assertEqual(supplied.ctypes.data%64,4)
        _,_,scratch = Executable._prepare_buffers(self.executable(64),{'x':np.zeros(8,'f4')},None,supplied)
        self.assertIs(scratch,supplied)
        owner.check()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeWorkspaceAlignmentTests(unittest.TestCase):
    def test_prepared_calls_export_and_caller_workspace(self):
        from aks import export_bundle, load_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'aligned-workspace'
        compiler = Compiler(cache_dir=root/'cache')
        x = input_tensor('x',(33,17))
        kernel = Kernel('aligned_loop',for_loop(3,x,lambda i,q:q+q.sum(0)))
        raw = np.ones((33,17),'f4')
        for backend in ('c','llvm'):
            exe = compiler.build(kernel,backend=backend)
            self.assertGreater(exe.workspace_bytes,0)
            call = exe.prepare(x=raw)
            if call._workspace.nbytes:
                self.assertEqual(call._workspace.ctypes.data%64,0)
            for _ in range(3):
                np.testing.assert_array_equal(call()[0],34**3)
            owner = guarded_empty((exe.workspace_bytes+64,),'u1')
            supplied = owner.array[4:4+exe.workspace_bytes]
            other = exe.prepare(x=raw,workspace=supplied)
            self.assertIs(other._workspace,supplied)
            np.testing.assert_array_equal(other()[0],34**3)
            owner.check()
            path = export_bundle(exe,root/backend)
            restored = load_bundle(path).prepare(x=raw)
            if restored._workspace.nbytes:
                self.assertEqual(restored._workspace.ctypes.data%64,0)
            np.testing.assert_array_equal(restored()[0],34**3)


if __name__=='__main__':
    unittest.main()
