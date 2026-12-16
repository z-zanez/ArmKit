"""Vector-sized FP32 products avoid SME setup without relaxing arithmetic."""
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, Target, input_tensor, jit, load_function
from aks.auto_schedule import _default_schedule, _default_seeds, _vector_sized_fp32_schedule
from aks.jit import _plan_source
from aks.runtime import Compiler
from aks.testing import guarded_empty
from test_auto_schedule import TARGET, offline_compiler


def product(a, b):
    return a @ b


def graph(m, n, k, dtype='f32', transpose=False):
    a = input_tensor('a', (k, m) if transpose else (m, k), dtype)
    return Kernel('small_default', (a.T if transpose else a) @ input_tensor('b', (k, n), dtype))


class SmallFP32DefaultTests(unittest.TestCase):
    def test_vector_width_boundary_and_views(self):
        for bits in (128, 256, 512, 1024, 2048):
            target = replace(TARGET, sve_bits=bits, sme_bits=bits)
            lanes = bits // 32
            for m, n, k in ((1, 2, 1), (lanes, lanes, lanes), (lanes-1, 2, lanes)):
                expected = Schedule(matrix_engine='sve', tile=(16 if m > 8 else 8, lanes, 1),
                                    vector_loop='split-full')
                for transpose in (False, True):
                    kernel = graph(m, n, k, transpose=transpose)
                    self.assertEqual(_vector_sized_fp32_schedule(kernel, target), expected)
                    for backend in ('llvm', 'c'):
                        self.assertEqual(next(_default_seeds(kernel, target, backend)).schedule, expected)
            for shape in ((0, 2, 1), (1, 2, 0), (lanes, 1, lanes),
                          (lanes+1, lanes, lanes), (lanes, lanes+1, lanes), (lanes, lanes, lanes+1)):
                self.assertIsNone(_vector_sized_fp32_schedule(graph(*shape), target))

    def test_precision_fusion_and_capability_exclusions(self):
        for dtype in ('f16', 'bf16', 'i8', 'f64'):
            self.assertIsNone(_vector_sized_fp32_schedule(graph(4, 4, 4, dtype), TARGET))
        a, b = input_tensor('a', (4, 4)), input_tensor('b', (4, 4))
        for node in ((a @ b).relu(), (a @ b).exp(), (a @ b) @ b, a + b):
            self.assertIsNone(_vector_sized_fp32_schedule(Kernel('excluded', node), TARGET))
        self.assertIsNone(_vector_sized_fp32_schedule(graph(4, 4, 4), Target('aarch64-linux-gnu')))

    def test_lazy_selection_and_legal_fallback(self):
        compiler = offline_compiler()
        kernel = graph(16, 16, 16)
        expected = _vector_sized_fp32_schedule(kernel, TARGET)
        for backend in ('llvm', 'c'):
            with patch.object(compiler, 'inspect', wraps=compiler.inspect) as inspect:
                actual = _default_schedule(kernel, compiler=compiler, target=TARGET, backend=backend)
            self.assertEqual(actual, expected)
            self.assertEqual(inspect.call_count, 1)
        original = compiler.inspect
        for reason in ('unsupported', 'workspace'):
            def inspect(kernel, *, schedule, **kwargs):
                if schedule == expected:
                    if reason == 'unsupported': raise NotImplementedError('SVE path unavailable')
                    return SimpleNamespace(workspace_bytes=(1 << 30) + 1)
                return original(kernel, schedule=schedule, **kwargs)
            with patch.object(compiler, 'inspect', side_effect=inspect):
                fallback = _default_schedule(kernel, compiler=compiler, target=TARGET, backend='llvm')
            self.assertIsNotNone(fallback)
            self.assertNotEqual(fallback, expected)
            self.assertEqual(fallback.math_mode, 'strict')

    def test_explicit_schedule_is_not_overridden(self):
        compiler = offline_compiler()
        for schedule in (Schedule(matrix_engine='sme'), Schedule(matrix_engine='sve', tile=(1, 16, 1))):
            with patch('aks.auto_schedule._default_seeds', side_effect=AssertionError('explicit plan ranked')):
                self.assertEqual(_plan_source(graph(16, 16, 16), compiler, TARGET, 'llvm', schedule), (schedule, None))

    def test_sixteen_rows_obey_accumulator_budget(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        for bits in (128, 256, 512, 1024, 2048):
            target = replace(TARGET, sve_bits=bits, sme_bits=bits)
            lanes = bits // 32
            kernel = graph(17, lanes + 1, 7)
            program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(16, lanes, 1)), target)
            for emitter in (VectorCEmitter(), VectorLLVMEmitter()):
                self.assertTrue(emitter.emit(program))
            with self.assertRaisesRegex(ValueError, '16 accumulator'):
                lower_sve(kernel, Schedule(matrix_engine='sve', tile=(16, 2 * lanes, 1)), target)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled LX2')
class SmallFP32NativeTests(unittest.TestCase):
    def test_default_replay_layouts_and_explicit_sme(self):
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'small-fp32-default'
        compiler = Compiler(cache_dir=root/'cache')
        rng = np.random.default_rng(1904822)
        for backend in ('llvm', 'c'):
            for m, n, k in ((3, 7, 5), (16, 16, 16), (16, 2, 16)):
                a = rng.integers(-4, 5, (m, k)).astype('f4')
                b = rng.integers(-4, 5, (k, n)).astype('f4')
                with jit(product, compiler=compiler, backend=backend) as function:
                    compiled = function.compile(a, b)
                    self.assertEqual(compiled.schedule, _vector_sized_fp32_schedule(graph(m, n, k), Target.host()))
                    output = guarded_empty((m, n), 'f4')
                    scratch = guarded_empty((compiled.workspace_bytes,), 'u1')
                    for left, right in ((a, b), (np.asfortranarray(a), b), (a[:, ::-1], b[::-1])):
                        expected = left.astype('f8') @ right.astype('f8')
                        with compiled.prepare(left, right, outputs=output.array, workspace=scratch.array) as call:
                            call()
                            np.testing.assert_array_equal(output.array, expected)
                            output.check(); scratch.check()
                    bundle = compiled.export(root/f'{backend}-{m}-{n}-{k}')
                    a *= -2
                    with patch.object(Compiler, 'build', side_effect=AssertionError('reload compiled')):
                        with load_function(bundle) as loaded:
                            np.testing.assert_array_equal(loaded(a, b), a.astype('f8') @ b.astype('f8'))
                explicit = Schedule(matrix_engine='sme')
                with jit(product, compiler=compiler, backend=backend, schedule=explicit) as function:
                    self.assertEqual(function.compile(a, b).schedule, explicit)
                    np.testing.assert_array_equal(function(a, b), a.astype('f8') @ b.astype('f8'))


if __name__ == '__main__':
    unittest.main()
