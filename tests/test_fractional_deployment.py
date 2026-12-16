"""Boundary exponents and standalone deployment of constant SVE powers."""
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, OperatorBundle, export_bundle, input_tensor, load_bundle


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class FractionalDeploymentTests(unittest.TestCase):
    def test_boundaries_and_promoted_half_inputs(self):
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'boundaries'
        compiler = Compiler(cache_dir=root)
        n = 8193
        rng = np.random.default_rng(741)
        raw = (rng.integers(1, 255, n, dtype='u4') << 23) | rng.integers(0, 1 << 23, n, dtype='u4')
        raw[:8] = [0x00800000, 0x00800001, 0x3f7fffff, 0x3f800000,
                   0x3f800001, 0x7f7fffff, 0x3fffffff, 0x40000000]
        choices = (2.**-149, 2.**-126, 2.**-24, .5-2.**-25, .5+2.**-24, 1.-2.**-24)
        x = input_tensor('x', (n,))
        kernel = Kernel('fractional_boundaries', tuple(x**c for c in choices))
        for backend in ('c', 'llvm'):
            exe = compiler.build(kernel, backend=backend)
            for got, c in zip(exe(x=raw.view('f4')), choices):
                ref = np.power(raw.view('f4').astype('f8'), float(np.float32(c))).astype('f4')
                ulp = np.abs(got.view('u4').astype('i8') - ref.view('u4').astype('i8'))
                self.assertLessEqual(int(ulp.max()), 4, (backend, c))
        x = input_tensor('x', (37,), 'f16')
        kernel = Kernel('fractional_promoted', x.cast('f32')**.37)
        values = np.linspace(.01, 30, 37).astype('f2')
        reference = np.power(values.astype('f8'), float(np.float32(.37))).astype('f4')
        for backend in ('c', 'llvm'):
            actual = compiler.build(kernel, backend=backend)(x=values)[0]
            ulp = np.abs(actual.view('u4').astype('i8') - reference.view('u4').astype('i8'))
            self.assertLessEqual(int(ulp.max()), 4)

    def test_export_without_python_compiler_or_cache(self):
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'deployment'
        compiler = Compiler(cache_dir=root / 'cache')
        x = input_tensor('x', (7,))
        kernel = Kernel('fractional_export', (x**.37, x**.8))
        values = np.arange(1, 8, dtype='f4')
        for backend in ('c', 'llvm'):
            exe = compiler.build(kernel, backend=backend)
            expected = exe(x=values)
            path = export_bundle(exe, root / backend)
            path = path.rename(path.with_name(backend + '-moved'))
            bundle = OperatorBundle(path)
            library = path / next(iter(bundle.manifest['libraries'].values()))['library']
            programs = []
            for language in ('c', 'c++'):
                app = root / (backend + '-' + language)
                subprocess.run([compiler.identity['compiler'], *compiler.toolchain.flags,
                    '-x', language, str(Path(__file__).with_name('fractional_probe.c')),
                    '-I', str(path/'include'), '-ldl', '-lm', '-o', str(app)],
                    check=True, capture_output=True, text=True)
                programs.append(app)
            hidden = compiler.cache.with_name('cache-unavailable')
            compiler.cache.rename(hidden)
            try:
                with patch('aks.runtime.Toolchain.discover', side_effect=AssertionError('compiler discovery')):
                    for got, want in zip(load_bundle(path)(x=values), expected):
                        np.testing.assert_array_equal(got.view('u4'), want.view('u4'))
                env = {**os.environ, 'PYTHONPATH':'', 'AKS_CC':'/missing-compiler', 'AKS_CACHE_DIR':'/missing-cache'}
                for app in programs:
                    result = subprocess.run([str(app), str(library)], env=env,
                        check=True, capture_output=True, text=True)
                    self.assertIn('FRACTIONAL_AOT_PASS', result.stdout)
            finally:
                hidden.rename(compiler.cache)
