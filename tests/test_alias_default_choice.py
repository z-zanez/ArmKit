"""Automatic exact-alias teams preserve ordinary outputs and explicit plans."""
from dataclasses import replace
from contextlib import ExitStack
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, input_tensor, jit, load_function
from aks.alias_choice import AliasChoice
from aks.default_plan_choice import default_choice_plan
from aks.jit import _plan_source
from test_auto_schedule import TARGET, offline_compiler


def scalar_first(x, a): return a*x
def scalar_last(x, a): return x*a


class AliasDefaultPolicyTests(unittest.TestCase):
    def test_current_default_boundaries(self):
        compiler = offline_compiler()
        with patch('aks.cache_locality.private_l2_bytes', return_value=768*1024):
            for n in (127, 262144, 524288, 786449, 1048575, 1048576, 1048593, 1179641, 1179648, 1179649, 4194304):
                x, a = input_tensor('x', (n,)), input_tensor('a', ())
                for backend in ('llvm', 'c'):
                    for value in (x*a, (x+a)*.5-.125, (abs(x)+a)*.375-x*.125, (x*x+a)*x*.125+x*.25):
                        kernel = Kernel('arithmetic', value)
                        base, composition = _plan_source(kernel, compiler, TARGET, backend, None, workers=32)
                        self.assertIsNone(composition)
                        plan = default_choice_plan(kernel, base, compiler=compiler, target=TARGET, backend=backend)
                        qualifies = base.threads == 32 and 8*n <= 16*(768*1024*3//4)
                        if qualifies:
                            selector, selected = plan
                            self.assertIs(type(selector), AliasChoice)
                            self.assertEqual(selected.threads, 16)
                            self.assertEqual(replace(selected, threads=base.threads, task_rows=base.task_rows), base)
                            selector.validate_kernel(kernel)
                        else:
                            self.assertIsNone(plan)

    def test_guarded_class_and_unknown_hardware(self):
        compiler = offline_compiler()
        n = 1048576
        x, a, y = input_tensor('x', (n,)), input_tensor('a', ()), input_tensor('y', (n,))
        base = Schedule(matrix_engine='sve', tile=(1,16,1), threads=32, task_rows=32768, task_policy='static')
        def plan(value, previous=base, target=TARGET):
            return default_choice_plan(Kernel('guarded', value), previous, compiler=compiler, target=target, backend='llvm')
        many = x
        for _ in range(9): many = many+a
        with patch('aks.cache_locality.private_l2_bytes', return_value=768*1024), \
                patch.object(compiler, 'inspect', return_value=SimpleNamespace(workspace_bytes=0)):
            selector, _ = plan(a*x)
            self.assertEqual(selector.input_index, 1)
            for value in (x, x+y, x.exp(), many, x.reshape((1024,1024))*a):
                self.assertIsNone(plan(value))
            self.assertIsNone(plan(x*a, replace(base, threads=1, task_rows=0, task_policy='dynamic')))
            for workers in (2, 4, 8, 16, 64):
                self.assertIsNone(plan(x*a, replace(base, threads=workers)))
            self.assertIsNone(plan(x*a, target=replace(TARGET, sve_bits=256)))
            for mode in ('strict', 'fast'):
                _, selected = plan(x*a, replace(base, math_mode=mode))
                self.assertEqual(selected.math_mode, mode)
        for cache in (None, 0, 512*1024, 1024*1024):
            with patch('aks.cache_locality.private_l2_bytes', return_value=cache):
                self.assertIsNone(plan(x*a))

    def test_legality_errors_remain_fallbacks(self):
        compiler = offline_compiler()
        x = input_tensor('x', (1048576,))
        kernel = Kernel('arithmetic', x*2)
        base = Schedule(matrix_engine='sve', tile=(1,16,1), threads=32, task_rows=32768, task_policy='static')
        with patch('aks.cache_locality.private_l2_bytes', return_value=768*1024):
            for failure in (ValueError('unsupported'), NotImplementedError('unsupported')):
                with patch.object(compiler, 'inspect', side_effect=failure):
                    self.assertIsNone(default_choice_plan(kernel, base, compiler=compiler, target=TARGET, backend='c'))
            with patch.object(compiler, 'inspect', return_value=SimpleNamespace(workspace_bytes=1<<31)):
                self.assertIsNone(default_choice_plan(kernel, base, compiler=compiler, target=TARGET, backend='c'))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated LX2')
class AliasDefaultNativeTests(unittest.TestCase):
    def test_jit_alias_distinct_reload_and_explicit(self):
        from aks.plan_choice import ChoiceExecutable
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'alias-default'
        compiler = Compiler(cache_dir=root/'cache')
        with NativePool(32, compiler=compiler) as pool, ExitStack() as guards:
            for name in ('aks.auto_schedule.tune', 'aks.auto_schedule.tune_cached',
                         'aks.source_tuning.tune_source', 'aks.native_timing.NativeTimer.measure'):
                guards.enter_context(patch(name, side_effect=AssertionError('profiling forbidden')))
            for backend in ('llvm', 'c'):
                for function in (scalar_first, scalar_last):
                    source = guarded_empty((1048593,), 'f4')
                    x = source.array
                    x.fill(.5)
                    a = np.array(.25, 'f4')
                    with jit(function, compiler=compiler, backend=backend, pool=pool) as fn:
                        compiled = fn.compile(x, a)
                        choice = compiled.executable
                        self.assertIs(type(choice), ChoiceExecutable)
                        self.assertIs(type(choice.selector), AliasChoice)
                        self.assertEqual([b.schedule.threads for b in choice.branches], [16, 32])
                        output = guarded_empty(x.shape, 'f4')
                        for alias in (False, True):
                            out = x if alias else output.array
                            x.fill(.5)
                            with compiled.prepare(x, a, outputs=out) as call:
                                self.assertIs(call.native_call.executable, choice.branches[0 if alias else 1])
                                call()
                            np.testing.assert_array_equal(out, .125)
                            if not alias: np.testing.assert_array_equal(x, .5)
                            source.check(); output.check()
                        destination = compiled.export(root/f'{backend}-{function.__name__}')
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                            with load_function(destination, pool=pool) as loaded:
                                for alias in (False, True):
                                    x.fill(-.75)
                                    out = x if alias else output.array
                                    with loaded.prepare(x, a, outputs=out) as call: call()
                                    np.testing.assert_array_equal(out, -.1875)
                        with patch('aks.default_plan_choice.with_default_choice', side_effect=AssertionError('explicit changed')):
                            with jit(function, compiler=compiler, backend=backend, pool=pool,
                                     schedule=choice.schedule) as explicit:
                                self.assertNotIsInstance(explicit.compile(x, a).executable, ChoiceExecutable)


if __name__ == '__main__': unittest.main(verbosity=2)
