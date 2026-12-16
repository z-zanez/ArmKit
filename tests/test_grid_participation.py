import os
from pathlib import Path
import subprocess
import unittest


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Linux required')
class NativeGridParticipationTests(unittest.TestCase):
    def test_dependency_bounds_and_entry_contracts(self):
        import aks.pool
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'grid-participation'
        root.mkdir(parents=True)
        native = Path(aks.pool.__file__).parent / 'native'
        compiler = Compiler(cache_dir=root / 'cache')
        binary = root / 'probe'
        command = [compiler.identity['compiler'], *compiler.toolchain.flags,
            '-std=c++17', '-O3', '-pthread', '-fopenmp', '-I' + str(native),
            '-DAKS_POOL_SOURCE="' + str(native / 'omp_execution.cpp') + '"',
            str(Path(__file__).with_name('grid_participation_probe.cpp')), '-lstdc++',
            '-Wl,-rpath,' + str(Path(os.environ['AKS_GCC_ROOT']) / 'lib64'), '-o', str(binary)]
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=120)
        (root / 'result.log').write_text(result.stdout + result.stderr)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('GRID_PARTICIPATION_PASS bounds=128 runs=864', result.stdout)
        print(result.stdout, end='')
