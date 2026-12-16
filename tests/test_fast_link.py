"""Fast compilation cannot inject process-wide floating-point startup code."""
import hashlib
import ctypes
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks.artifact_reuse import artifact_scope
from aks.runtime import Compiler
import numpy as np


class FastLinkTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.compiler = Compiler.__new__(Compiler)
        self.compiler.cache = Path(directory.name)
        self.compiler.toolchain = SimpleNamespace(flags=())
        self.compiler.identity = dict(compiler='fixture-cc',version='fixture',triple='aarch64')
        self.source = 'int aks_kernel(void) {return 0;}\n'
        self.meta = dict(flags=['-O3','-shared','-fPIC','-ffast-math'],
            link_flags=['-O3','-shared','-fPIC','-fno-fast-math'],
            source_sha256=hashlib.sha256(self.source.encode()).hexdigest(),schedule={'tile':[1,16,1]})
        self.calls = []

    def run_command(self, command, **kwargs):
        self.calls.append(command)
        output = Path(command[command.index('-o')+1])
        if '-c' in command:
            self.assertIn('-ffast-math',command)
            self.assertNotIn('-shared',command)
            output.write_bytes(b'object')
        else:
            self.assertNotIn('-ffast-math',command)
            self.assertIn('-fno-fast-math',command)
            source = next(Path(p) for p in command if p.endswith('.o'))
            self.assertEqual(source.read_bytes(),b'object')
            output.write_bytes(b'library')
        return SimpleNamespace(returncode=0,stdout='',stderr='')

    def test_split_build_cache_and_reuse_provenance(self):
        with patch('aks.runtime.subprocess.run',side_effect=self.run_command),artifact_scope(self.compiler):
            path,saved = self.compiler._build_artifact(self.source,'c',self.meta)
            self.assertEqual(len(self.calls),2)
            self.assertEqual(saved['commands'],self.calls)
            self.assertEqual(saved['command'],self.calls[-1])
            self.assertEqual(path.read_bytes(),b'library')
            self.compiler._build_artifact(self.source,'c',self.meta)
            changed = dict(self.meta,schedule={'tile':[1,32,1]})
            _,copied = self.compiler._build_artifact(self.source,'c',changed)
            self.assertEqual(len(self.calls),2)
            self.assertEqual(copied['commands'],saved['commands'])
            self.assertEqual(copied['build_reuse']['source_artifact'],str(path))

    def test_failed_link_does_not_publish(self):
        def fail(command,**kwargs):
            if '-c' in command: return self.run_command(command,**kwargs)
            return SimpleNamespace(returncode=1,stdout='',stderr='link failed')
        with patch('aks.runtime.subprocess.run',side_effect=fail):
            with self.assertRaisesRegex(RuntimeError,'link failed'):
                self.compiler._build_artifact(self.source,'c',self.meta)
        self.assertFalse(list(self.compiler.cache.rglob('artifact.json')))
        self.assertFalse(list(self.compiler.cache.rglob('kernel.so')))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','requires allocated LX2')
class NativeFastLinkTests(unittest.TestCase):
    def test_scalar_fast_loading_preserves_fpcr(self):
        from aks import Kernel, Schedule, input_tensor
        ctl = ctypes.CDLL(os.environ['AKS_BFLOAT_SME_CONTROL'])
        ctl.aks_read_fpcr.restype = ctypes.c_uint64
        ctl.aks_write_fpcr.argtypes = [ctypes.c_uint64]
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'fast-link')
        x = input_tensor('x',(17,))
        graph = Kernel('fast_scalar',x*2+1)
        previous = ctl.aks_read_fpcr()
        try:
            for backend in ('llvm','c'):
                ctl.aks_write_fpcr(previous & ~((3<<22)|(1<<24)))
                before = ctl.aks_read_fpcr()
                executable = compiler.build(graph,backend=backend,schedule=Schedule(math_mode='fast'))
                self.assertEqual(ctl.aks_read_fpcr(),before)
                data = np.arange(17,dtype='f4')
                np.testing.assert_array_equal(executable(x=data)[0],data*2+1)
                self.assertEqual(ctl.aks_read_fpcr(),before)
        finally:
            ctl.aks_write_fpcr(previous)


if __name__=='__main__': unittest.main()
