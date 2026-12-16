"""Execute the platform-independent C++ interpreter on an explicit host compiler."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


@unittest.skipUnless(os.environ.get('AKS_LOOP_HOST_CXX'), 'explicit host C++ compiler required')
class LoopProgramHostTests(unittest.TestCase):
    def test_native_interpreter_without_linux_pool(self):
        import aks
        native = Path(aks.__file__).parent / 'native'
        source = Path(__file__).parent / 'native/loop_program.cpp'
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / ('loop.exe' if os.name == 'nt' else 'loop')
            command = [os.environ['AKS_LOOP_HOST_CXX'], '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                       '-I'+str(native), str(source), '-o', str(binary)]
            if os.name == 'nt': command += ['-static-libgcc', '-static-libstdc++']
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
            result = subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=15)
            self.assertIn('LOOP_PROGRAM_HOST_PASS', result.stdout)


if __name__ == '__main__': unittest.main()
