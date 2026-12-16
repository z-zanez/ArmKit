"""Installed default dispatch, not a generated experimental replacement."""
from contextlib import ExitStack
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import aks.pool


class DispatchSourceTests(unittest.TestCase):
    def test_standalone_uses_openmp(self):
        native = Path(aks.pool.__file__).parent / 'native'
        source = (native / 'omp_execution.cpp').read_text()
        self.assertIn('#pragma omp parallel', source)
        self.assertNotIn('pthread_create(', source)
        self.assertFalse((native / 'pool.cpp').exists())


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 only')
class NativeDispatchTests(unittest.TestCase):
    def test_dependency_bound_in_installed_source(self):
        from aks.runtime import Compiler
        native = Path(aks.pool.__file__).parent / 'native'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = Compiler(cache_dir=root / 'cache')
            binary = root / 'probe'
            command = [compiler.identity['compiler'], *compiler.toolchain.flags,
                '-std=c++17', '-O3', '-pthread', '-fopenmp', '-I' + str(native),
                '-DAKS_BOUNDED_SOURCE="' + str(native / 'omp_execution.cpp') + '"',
                str(Path(__file__).with_name('bounded_graph_probe.cpp')), '-lstdc++',
                '-Wl,-rpath,' + str(Path(os.environ['AKS_GCC_ROOT']) / 'lib64'), '-o', str(binary)]
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
            result = subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=60)
            self.assertIn('BOUNDED_GRAPH_PASS', result.stdout)
            print(result.stdout, end='')

    def test_root32_budget_and_cpu_binding(self):
        from aks.pool import NativePool
        from aks.runtime import PreparedCall
        prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)
        cpus = sorted(os.sched_getaffinity(0))[:32]
        self.assertEqual(len(cpus), 32)
        seen, calls = [], []
        for index in range(35):
            callback = prototype(lambda *_, i=index: seen.append((i, tuple(os.sched_getaffinity(0)))) or 0)
            calls.append(PreparedCall(SimpleNamespace(_call=callback, _check_target=lambda *_: None),
                                     (), (), np.empty(0, 'u1')))
        with NativePool(32, cpus=cpus) as pool:
            plans = []
            for budget in (1, 31, 2, 32, 3, 16, 4, 8):
                view = pool._worker_view(budget)
                allowed = {(cpu,) for cpu in cpus[:budget]}
                stage = view.prepare_stages([calls[:1], calls[1:3], [], calls[3:]],
                    policies=['static', 'dynamic', 'static', 'static'])
                plans.append((allowed, stage, view.prepare_graph(calls, policy='ready')))
            for repeat in range(8):
                for allowed, stage, graph in plans if repeat % 2 else reversed(plans):
                    for plan in (stage, graph):
                        time.sleep(.001)
                        seen.clear()
                        plan()
                        self.assertEqual(sorted(i for i, _ in seen), list(range(35)))
                        self.assertTrue({mask for _, mask in seen} <= allowed)

    def test_new_pool_retained_numerics_export_and_fresh_reload(self):
        from aks import CpuTopology, Kernel, Schedule, input_tensor
        from aks.plan_choice import ChoiceExecutable, StrideChoice
        from aks.pool import NativePool
        from aks.plan_choice_bundle import ChoiceBundle
        from aks.runtime import Compiler, file_hash
        from test_choice_function_bundle import inputs
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'default-dispatch'
        root.mkdir(parents=True)
        fixtures = root / 'fixtures'
        compiler = Compiler(cache_dir=root / 'cache')
        cpus = CpuTopology.host().select(32, policy='single-numa')
        rows = []
        with NativePool(32, cpus=cpus, compiler=compiler) as pool, ExitStack() as forbidden:
            library = dict(path=str(pool.library), sha256=file_hash(pool.library))
            graph = Kernel('dispatch_choice', input_tensor('a', (513, 1025)).T @
                           input_tensor('x', (513, 1)))
            selector = StrideChoice((2, 2), (((0, 1025), (1, 1), (2, 1), (3, 1)),))
            # Build fixtures with this runtime ABI before forbidding compilation
            # throughout loading, execution, export and fresh-process replay.
            for backend in ('llvm', 'c'):
                plans = tuple(compiler.build(graph, backend=backend, target=pool.target, pool=pool,
                    schedule=Schedule(matrix_engine='sve', tile=(1, 16, 1), threads=32,
                                      task_rows=width, output_layout='strided'))
                    for width in (64, 128))
                ChoiceExecutable(selector, plans).export(fixtures / (backend + '-strict-513x1025'))
            for name in ('aks.auto_schedule.tune', 'aks.auto_schedule.tune_cached',
                         'aks.runtime.Compiler.compile', 'aks.runtime.Compiler.build',
                         'aks.native_timing.NativeTimer.measure'):
                forbidden.enter_context(patch(name, side_effect=AssertionError('unexpected tuning/build: ' + name)))
            for backend in ('llvm', 'c'):
                bundle = ChoiceBundle(fixtures / (backend + '-strict-513x1025'))
                choice = bundle.load(pool=pool)
                for layout in ('C', 'F', 'negative_k', 'negative_output', 'strided'):
                    a, x, expected = inputs(513, 1025, layout)
                    names = tuple(node.attr('name') for node in choice.kernel.inputs)
                    call = choice.prepare(**dict(zip(names, (a, x))))
                    self.assertEqual(file_hash(call._batch.pool.library), library['sha256'])
                    np.testing.assert_array_equal(call()[0], expected)
                    a *= -1
                    np.testing.assert_array_equal(call()[0], -expected)
                    rows.append(dict(backend=backend, layout=layout))
                choice.export(root / backend)
        script = '''import sys,numpy as np
import numpy.testing
from unittest.mock import patch
from aks import CpuTopology
from aks.plan_choice_bundle import ChoiceBundle
from aks.runtime import file_hash
with patch('aks.runtime.Compiler.__init__',side_effect=AssertionError('compiler forbidden')), patch('subprocess.run',side_effect=AssertionError('subprocess forbidden')):
    bundle=ChoiceBundle(sys.argv[1])
    with bundle.create_pool(cpus=CpuTopology.host().select(32,policy='single-numa')) as pool:
        assert file_hash(pool.library)==sys.argv[2]
        choice=bundle.load(pool=pool)
        for a in (np.ones((513,1025),dtype='f4'),np.ones((1025,513),dtype='f4').T,np.ones((513,2050),dtype='f4')[:,::2]):
            x=np.ones((513,1),dtype='f4')
            names=tuple(node.attr('name') for node in choice.kernel.inputs)
            np.testing.assert_array_equal(choice(**dict(zip(names,(a,x))))[0],np.full((1025,1),513,dtype='f4'))
print('DEFAULT_DISPATCH_FRESH_PASS')
'''
        for backend in ('llvm', 'c'):
            result = subprocess.run([sys.executable, '-B', '-c', script,
                str(root / backend), library['sha256']], capture_output=True, text=True, timeout=120)
            (root / (backend + '-reload.log')).write_text(result.stdout + result.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('DEFAULT_DISPATCH_FRESH_PASS', result.stdout)
        (root / 'report.json').write_text(json.dumps(dict(rows=rows, library=library,
            profiling=False, numerical_recompilation=False, fresh_reload=True), indent=2) + '\n')


if __name__ == '__main__':
    unittest.main(verbosity=2)
