"""Cache admission and serialized lowering for the automatic streaming prefix."""
from dataclasses import dataclass, replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.alias_choice import AliasChoice
from aks.parallel import ParallelExecutable
from aks import l2_stream_prefix as prefix
from test_auto_schedule import TARGET


@dataclass
class Program:
    schedule: Schedule


class ExpectedFailure(Exception):
    pass


class StreamPrefixTests(unittest.TestCase):
    def setUp(self):
        self.schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), threads=32,
                                 task_rows=4096, task_axis=0, task_policy='static')
        self.kernel = Kernel('scale', input_tensor('x', (4194304,))*.5)
        self.target = replace(TARGET, sve_bits=512)

    def test_cache_footprint_and_alias_guard(self):
        selector, widened = prefix.select(self.kernel, self.schedule, self.target, 768*1024)
        self.assertNotIsInstance(selector, AliasChoice)
        self.assertEqual(widened.tile, (1, 64, 1))
        self.assertEqual(widened.vector_loop, 'split-full')
        alias, _ = prefix.select(self.kernel, replace(self.schedule, task_rows=131072), self.target, 768*1024)
        self.assertIsInstance(alias, AliasChoice)
        self.assertIsNone(prefix.select(self.kernel, replace(self.schedule, task_rows=196608), self.target, 768*1024))

    def test_ineligible_plans_and_short_loops(self):
        for changes in ({'threads': 1, 'task_rows': 0, 'task_policy': 'dynamic'},
                        {'task_policy': 'dynamic'}, {'math_mode': 'fast'},
                        {'task_rows': 511}, {'tile': (1, 32, 1)}, {'vector_loop': 'split-full'}):
            with self.subTest(changes=changes):
                self.assertIsNone(prefix.select(self.kernel, replace(self.schedule, **changes), self.target, 768*1024))
        for cache in (None, 0, -1):
            self.assertIsNone(prefix.select(self.kernel, self.schedule, self.target, cache))

    def test_multiple_input_streams_stay_unchanged(self):
        kernel = Kernel('add', input_tensor('x', (4194304,))+input_tensor('y', (4194304,)))
        self.assertIsNone(prefix.select(kernel, self.schedule, self.target, 768*1024))

    def test_success_restores_public_schedule(self):
        schedule = replace(self.schedule, _stream_prefix=True)
        lowerer = SimpleNamespace(schedule=schedule, lanes=16)
        def lower():
            self.assertEqual(lowerer.schedule.tile, (1, 64, 1))
            return Program(lowerer.schedule)
        result = prefix.lower_prefix(lowerer, lower)
        self.assertEqual(result.schedule, schedule)
        self.assertEqual(lowerer.schedule, schedule)
        self.assertEqual(Schedule(**schedule.to_dict()), schedule)

    def test_failure_restores_lowerer(self):
        schedule = replace(self.schedule, _stream_prefix=True)
        lowerer = SimpleNamespace(schedule=schedule, lanes=16)
        def fail():
            raise ExpectedFailure()
        with self.assertRaises(ExpectedFailure):
            prefix.lower_prefix(lowerer, fail)
        self.assertEqual(lowerer.schedule, schedule)

    def test_inactive_and_direct_reads_remain_unchanged(self):
        lowerer = SimpleNamespace(schedule=self.schedule, lanes=16)
        self.assertIs(prefix.lower_prefix(lowerer, lambda: self.schedule), self.schedule)
        lowerer.schedule = replace(self.schedule, _stream_prefix=True)
        lowerer.pointwise_direct_reads = True
        self.assertIs(prefix.lower_prefix(lowerer, lambda: self.schedule), self.schedule)

    def test_policy_does_not_change_numerical_contract(self):
        from aks.plan_choice import _plan_contract
        self.assertEqual(_plan_contract(self.kernel, self.schedule),
                         _plan_contract(self.kernel, replace(self.schedule, _stream_prefix=True)))
        with self.assertRaises(ValueError):
            replace(self.schedule, math_mode='fast', _stream_prefix=True)

    def test_compiler_receives_explicit_decision(self):
        class FailingCompiler:
            def build(self, *args, **kwargs):
                if not kwargs['schedule']._stream_prefix:
                    raise AssertionError('missing serialized lowering decision')
                raise ExpectedFailure()
        fallback = object.__new__(ParallelExecutable)
        fallback.kernel, fallback.schedule, fallback.pool = self.kernel, self.schedule, None
        with patch.object(prefix, 'select', return_value=(None, self.schedule)), \
             patch('aks.cache_locality.private_l2_bytes', return_value=768*1024):
            with self.assertRaises(ExpectedFailure):
                prefix.with_stream_prefix(fallback, compiler=FailingCompiler(), target=self.target, backend='c')
        self.assertFalse(fallback.schedule._stream_prefix)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class StreamPrefixNativeTests(unittest.TestCase):
    def test_fresh_inputs_strides_and_compiler_free_reload(self):
        import numpy as np
        from aks import CpuTopology, Target
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.plan_choice_bundle import ChoiceBundle
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'stream-prefix'
        compiler = Compiler(cache_dir=root / 'cache')
        target = Target.host()
        lanes = target.sve_bits // 32
        schedule = Schedule(matrix_engine='sve', tile=(1, lanes, 1), threads=4,
                            task_rows=4096, task_policy='static')
        graph = Kernel('scale', input_tensor('x', (65539,)) * .5)
        cpus = CpuTopology.host().select(4, policy='single-numa')
        with NativePool(4, cpus=cpus, compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                fallback = compiler.build(graph, schedule=schedule, target=target, backend=backend, pool=pool)
                with patch('aks.cache_locality.private_l2_bytes', return_value=768*1024):
                    choice = prefix.with_stream_prefix(fallback, compiler=compiler, target=target, backend=backend)
                self.assertTrue(choice.branches[0].schedule._stream_prefix)
                self.assertFalse(choice.branches[1].schedule._stream_prefix)
                destination = choice.export(root / backend)
                with patch.object(Compiler, 'build', side_effect=AssertionError('recompiled')):
                    restored = ChoiceBundle(destination).load(pool=pool)
                    for stride in (1, 2, -1):
                        x = np.arange(65539 * abs(stride), dtype='f4')[::stride]
                        out = np.empty(x.shape, 'f4')
                        for executable in (choice, restored):
                            call = executable.prepare(x=x, outputs=(out,))
                            for multiplier in (1., -.5):
                                x *= multiplier
                                call()
                                np.testing.assert_array_equal(out, x * .5)


if __name__ == '__main__':
    unittest.main()
