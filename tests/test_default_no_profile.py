"""Ordinary compilation must not require user timing or a tuning database."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, jit
from aks.jit import _plan_source
from test_auto_schedule import TARGET, offline_compiler


def affine(x): return x * 2 + 1


@contextmanager
def no_profile():
    with ExitStack() as stack:
        # Resolve the lazy consumer before patching the function it imports.
        for name in ('aks.source_tuning.tune_source', 'aks.auto_schedule.tune',
                     'aks.auto_schedule.tune_cached', 'aks.tuning.tune',
                     'aks.native_timing.NativeTimer.measure', 'subprocess.run'):
            stack.enter_context(patch(name, side_effect=AssertionError('default path profiled: ' + name)))
        yield


class NoProfileTests(unittest.TestCase):
    def test_guard_does_not_leak_mocks_into_lazy_imports(self):
        import aks
        script = (
            'import inspect,sys; sys.path[:0]=sys.argv[1:]; '
            'from test_default_no_profile import no_profile; '
            'assert "aks.source_tuning" not in sys.modules; '
            'guard=no_profile(); guard.__enter__(); guard.__exit__(None,None,None); '
            'from aks import source_tuning,tuning; '
            'assert source_tuning.tune is tuning.tune; '
            'assert "rounds" in inspect.signature(source_tuning.tune).parameters'
        )
        result = subprocess.run([sys.executable, '-I', '-B', '-c', script,
                                 str(Path(aks.__file__).resolve().parents[1]),
                                 str(Path(__file__).resolve().parent)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_default_planning_uses_metadata_not_measurements(self):
        compiler = offline_compiler()
        cases = []
        for m, k in ((17, 19), (128, 128), (769, 257), (1025, 513), (1537, 1027)):
            a = input_tensor('a', (m, k))
            x = input_tensor('x', (k, 1))
            z = input_tensor('z', (m, 1))
            cases.extend((Kernel('normal', a @ x), Kernel('transpose', a.T @ z)))
        for size in (17, 1025, 262147):
            x = input_tensor('x', (size,))
            cases.extend((Kernel('affine', x*2+1), Kernel('exp', x.exp())))
        count = 0
        with no_profile():
            for backend in ('llvm', 'c'):
                for workers in (1, 32):
                    for kernel in cases:
                        with self.subTest(backend=backend, workers=workers, kernel=kernel.name, shape=kernel.outputs[0].shape):
                            schedule, composition = _plan_source(kernel, compiler, TARGET, backend, None, workers=workers)
                            self.assertTrue(schedule is not None or composition is not None)
                            count += 1
                    explicit = Schedule(matrix_engine='sve', tile=(1, 64, 1))
                    self.assertEqual(_plan_source(cases[0], compiler, TARGET, backend, explicit, workers=workers),
                                     (explicit, None))
        self.assertEqual(count, 64)
        print('DEFAULT_NO_PROFILE_PLANS_PASS 64 metadata-only plans', flush=True)

    def test_jit_compile_does_not_start_tuning(self):
        for backend in ('llvm', 'c'):
            compiler = offline_compiler()
            def build(kernel, **options):
                return SimpleNamespace(kernel=kernel, workspace_bytes=0, schedule=options['schedule'])
            with no_profile(), patch.object(compiler, 'build', side_effect=build) as built:
                with jit(affine, compiler=compiler, target=TARGET, backend=backend) as function:
                    x = np.ones((37, 19), 'f4')
                    first = function.compile(x)
                    self.assertIs(function.compile(x[:, ::-1]), first)
                    self.assertEqual(built.call_count, 1)
        print('DEFAULT_NO_PROFILE_JIT_PASS both backends; numerical build stubbed', flush=True)


if __name__ == '__main__': unittest.main(verbosity=2)
