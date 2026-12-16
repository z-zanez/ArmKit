"""Regression coverage for singleton stages in the supported pool runtime."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import aks.pool


class StageTailTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 only')
    def test_native_tail_contract(self):
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as folder:
            compiler = Compiler(cache_dir=folder)
            with aks.pool.NativePool(4, compiler=compiler) as pool:
                binary = Path(folder) / 'stage-tail-probe'
                command = [compiler.identity['compiler'], *compiler.toolchain.flags,
                    '-std=c++17', '-O2', '-pthread',
                    '-I' + str(Path(aks.pool.__file__).parent / 'native'),
                    str(Path(__file__).with_name('stage_tail_probe.cpp')), str(pool.library),
                    '-lstdc++', '-Wl,-rpath,' + str(pool.library.parent),
                    '-Wl,-rpath,' + str(Path(os.environ['AKS_GCC_ROOT']) / 'lib64'), '-o', str(binary)]
                subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
                result = subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=60)
                self.assertIn('STAGE_TAIL_PROBE_PASS', result.stdout)
                print(result.stdout, end='')



if __name__ == '__main__':
    unittest.main()
