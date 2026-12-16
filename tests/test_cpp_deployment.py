"""Compile and run the documented C++ consumer without Python at runtime."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from aks import Kernel, Schedule, Target, export_bundle, export_native_bundle, input_tensor
from aks.pool import NativePool
from aks.runtime import Compiler, file_hash


def consumer_schedule(target, threads=1):
    return Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 16, 1),
                    threads=threads, output_layout='strided')


class CppDeploymentFixtureTests(unittest.TestCase):
    def test_consumer_schedule_lowers_for_target_vector_lengths(self):
        from aks.arm import lower_sve
        x = input_tensor('x', (35,))
        for bits in (128, 256, 512):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = consumer_schedule(target)
            lower_sve(Kernel('cpp_consumer', x * 2 + 1), schedule, target)
            self.assertEqual(schedule.output_layout, 'strided')


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native target required')
class CppDeploymentTests(unittest.TestCase):
    def test_cpp17_consumer_with_both_backends_and_pool(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'cpp-deployment'
            root.mkdir(parents=True)
            compiler = Compiler(cache_dir=root / 'cache')
            target = Target.host()
            x = input_tensor('x', (35,))
            kernel = Kernel('cpp_consumer', x * 2 + 1)
            source = Path(__file__).resolve().parents[1] / 'examples/native_consumer.cpp'
            probe = root / 'consumer'
            records = []
            with NativePool(2, compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    for parallel in (False, True):
                        name = f'{backend}-{int(parallel)}'
                        executable = compiler.build(kernel, backend=backend,
                            schedule=consumer_schedule(target, 2 if parallel else 1),
                            pool=pool if parallel else None)
                        bundle = export_bundle(executable, root / (name + '-bundle'))
                        exported = export_native_bundle(bundle, root / (name + '-native'), compiler=compiler)
                        moved = exported.rename(root / (name + '-relocated'))
                        if not probe.exists():
                            command = [compiler.identity['compiler'], *compiler.toolchain.flags,
                                '-x', 'c++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                                '-I' + str(moved / 'include'), str(source), '-ldl', '-lstdc++', '-o', str(probe)]
                            if os.environ.get('AKS_GCC_ROOT'):
                                command.append('-Wl,-rpath,' + str(Path(os.environ['AKS_GCC_ROOT']) / 'lib64'))
                            result = subprocess.run(command, capture_output=True, text=True, timeout=120)
                            (root / 'compile.log').write_text(result.stdout + result.stderr)
                            self.assertEqual(result.returncode, 0, result.stderr)
                        environment = dict(os.environ, PATH='/no-python-or-compiler',
                                           PYTHONPATH='', PYTHONHOME='', AKS_CC='/no-compiler')
                        result = subprocess.run([str(probe), str(moved)], env=environment,
                                                capture_output=True, text=True, timeout=60)
                        (root / (name + '.log')).write_text(result.stdout + result.stderr)
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        self.assertIn('NATIVE_CPP_CONSUMER_PASS', result.stdout)
                        records.append(dict(backend=backend, parallel=parallel, replays=3,
                                            strided_guards=True, readonly_rejected=True, relocated=True))
            (root / 'results.json').write_text(json.dumps(dict(cases=records,
                consumer_build_command=command,
                consumer_sha256=file_hash(probe), source_sha256=file_hash(source),
                performance_qualified=False), indent=2) + '\n')


if __name__ == '__main__':
    unittest.main()
