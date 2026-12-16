"""Metadata-only defaults and conservative graph embedding, without profiling."""
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, jit, load_function
from aks.default_plan_choice import default_choice_plan
from aks.plan_choice import ChoiceExecutable, StrideChoice
from aks.plan_choice_bundle import ChoiceBundle
from aks.runtime import Compiler
from test_auto_schedule import TARGET, offline_compiler
from test_choice_function_bundle import inputs


def transposed_matvec(a, x):
    return a.T @ x


def kernel(k, m, *, dtype='f32', expression='transpose'):
    a = input_tensor('a', (k, m), dtype)
    x = input_tensor('x', (k, 1), dtype)
    if expression == 'normal': return Kernel('normal', a @ input_tensor('x', (m, 1), dtype))
    if expression == 'slice': return Kernel('slice', a[:, :].T @ x)
    return Kernel('transposed_matvec', a.T @ x)


class DefaultChoicePolicyTests(unittest.TestCase):
    def setUp(self):
        self.compiler = offline_compiler()
        self.base = Schedule(matrix_engine='sve', tile=(4, 64, 1), threads=32,
                             task_policy='static', task_shape=(32, 0))

    def plan(self, graph, schedule=None, target=TARGET):
        return default_choice_plan(graph, schedule or self.base,
            compiler=self.compiler, target=target, backend='llvm')

    def test_shape_classes_and_complete_layout_guards(self):
        count = 0
        with patch('aks.cache_locality.private_l2_bytes', return_value=768*1024), \
                patch.object(self.compiler, 'inspect', return_value=SimpleNamespace(workspace_bytes=0)):
            for k in (257, 513, 769, 1024, 1280, 1537, 2048):
                for m in (257, 641, 768, 1025, 1536, 2049):
                    graph = kernel(k, m)
                    selected = self.plan(graph)
                    needed = max(8, (4*k*m+393215)//393216)
                    workers = 1 << (needed-1).bit_length()
                    if workers >= 32:
                        self.assertIsNone(selected)
                    else:
                        selector, candidate = selected
                        self.assertEqual(candidate.threads, workers)
                        self.assertEqual(candidate.task_shape[0] % 16, 0)
                        self.assertEqual(selector.select((m, 1, 1, 1)), 0)
                        for slot in range(4):
                            strides = [m, 1, 1, 1]
                            strides[slot] *= -1
                            self.assertEqual(selector.select(tuple(strides)), 1)
                        self.assertEqual(selector.select((m*2, 2, 2, 1)), 1)
                    count += 1
        self.assertEqual(count, 42)

    def test_unsupported_classes_keep_original(self):
        with patch('aks.cache_locality.private_l2_bytes', return_value=768*1024), \
                patch.object(self.compiler, 'inspect', return_value=SimpleNamespace(workspace_bytes=0)):
            for change in (dict(threads=8), dict(threads=16), dict(matrix_engine='sme'),
                           dict(shared_packing=True), dict(task_policy='dynamic'),
                           dict(task_shape=(0, 32))):
                self.assertIsNone(self.plan(kernel(1024, 1024), replace(self.base, **change)))
            for dtype in ('f16', 'bf16', 'i8'):
                self.assertIsNone(self.plan(kernel(1024, 1024, dtype=dtype)))
            for expr in ('normal', 'slice'):
                self.assertIsNone(self.plan(kernel(1024, 1024, expression=expr)))
            self.assertIsNone(self.plan(kernel(1024, 1024), target=replace(TARGET, sve_bits=256)))
        for capacity in (None, 0, -1):
            with patch('aks.cache_locality.private_l2_bytes', return_value=capacity):
                self.assertIsNone(self.plan(kernel(1024, 1024)))

    def test_legality_workspace_and_compiler_errors(self):
        graph = kernel(1024, 1024)
        with patch('aks.cache_locality.private_l2_bytes', return_value=768*1024):
            for error in (ValueError('unsupported'), NotImplementedError('unsupported')):
                with patch.object(self.compiler, 'inspect', side_effect=error):
                    self.assertIsNone(self.plan(graph))
            with patch.object(self.compiler, 'inspect', return_value=SimpleNamespace(workspace_bytes=1 << 31)):
                self.assertIsNone(self.plan(graph))
            with patch.object(self.compiler, 'inspect', side_effect=RuntimeError('compiler error')):
                with self.assertRaisesRegex(RuntimeError, 'compiler error'): self.plan(graph)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled LX2')
class DefaultChoiceNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks import CpuTopology
        cls.cpus = CpuTopology.host().select(32, policy='single-numa')
        os.sched_setaffinity(0, cls.cpus)
        cls.fixtures = Path(os.environ['AKS_CHOICE_FUNCTION_FIXTURES'])
        cls.root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'default-choice'
        cls.root.mkdir(parents=True)
        cls.compiler = Compiler(cache_dir=cls.root/'cache')

    def forbidden(self):
        scope = ExitStack()
        for name in ('aks.auto_schedule.tune', 'aks.auto_schedule.tune_cached',
                     'aks.source_tuning.tune_source', 'aks.tuning.tune',
                     'aks.native_timing.NativeTimer.measure', 'subprocess.run',
                     'aks.runtime.Compiler.compile'):
            scope.enter_context(patch(name, side_effect=AssertionError('unexpected profile/build: '+name)))
        return scope

    def test_jit_default_retained_contracts_and_explicit_override(self):
        from aks.function_bundle import FunctionBundle
        rows = []
        for backend in ('llvm', 'c'):
            for k, m in ((1024, 1024), (513, 1025), (1280, 768)):
                key = f'{backend}-fast-{k}x{m}'
                bundle = ChoiceBundle(self.fixtures/key)
                with bundle.create_pool(cpus=self.cpus) as pool:
                    historical = bundle.load(pool=pool)
                    a, x, expected = inputs(k, m, 'C')
                    # Current geometry can differ from historical fast exports.
                    with jit(transposed_matvec, compiler=self.compiler, backend=backend, pool=pool) as fresh:
                        current = fresh.compile(a, x)
                        self.assertEqual(current.schedule.math_mode, 'fast')
                        self.assertIs(type(current.executable), ChoiceExecutable)
                        current_path = current.export(self.root / f'current-{key}')
                    retained = FunctionBundle(current_path).native.load(pool=pool)
                    builds = []
                    def build(graph, *, schedule, target, backend, pool):
                        self.assertEqual(graph.digest, retained.kernel.digest)
                        self.assertEqual(target, retained.pool.target)
                        self.assertIs(pool, retained.pool)
                        branch = next((b for b in retained.branches if b.schedule == schedule), None)
                        self.assertIsNotNone(branch, repr(schedule))
                        builds.append(schedule)
                        return branch
                    with self.forbidden(), patch.object(self.compiler, 'build', side_effect=build):
                        with jit(transposed_matvec, compiler=self.compiler, backend=backend, pool=pool) as fn:
                            a, x, expected = inputs(k, m, 'C')
                            compiled = fn.compile(a, x)
                            self.assertIs(type(compiled.executable), ChoiceExecutable)
                            self.assertEqual(builds, [retained.branches[1].schedule, retained.branches[0].schedule])
                            self.assertEqual(compiled.executable.selector, retained.selector)
                            for layout in ('C', 'F', 'negative_k', 'negative_output', 'strided'):
                                a, x, expected = inputs(k, m, layout)
                                names = tuple(n.attr('name') for n in historical.kernel.inputs)
                                np.testing.assert_array_equal(historical(**dict(zip(names, (a, x))))[0], expected)
                                self.assertIs(fn.compile(a, x), compiled)
                                with compiled.prepare(a, x) as prepared:
                                    call = prepared.native_call
                                    self.assertIs(call.executable, retained.branches[0 if layout == 'C' else 1])
                                    with patch.object(StrideChoice, 'select', side_effect=AssertionError('replay selected')):
                                        np.testing.assert_array_equal(prepared(), expected)
                                rows.append(dict(key=key, layout=layout))
                            exported = compiled.export(self.root/key)
                            with load_function(exported, pool=pool) as loaded:
                                np.testing.assert_array_equal(loaded(a, x), expected)
                        for branch in retained.branches:
                            with patch('aks.default_plan_choice.with_default_choice',
                                       side_effect=AssertionError('overrode explicit schedule')):
                                with jit(transposed_matvec, compiler=self.compiler, backend=backend,
                                         pool=pool, schedule=branch.schedule) as explicit:
                                    self.assertIs(explicit.compile(a, x).executable, branch)
        self.assertEqual(len(rows), 30)
        (self.root/'report.json').write_text(json.dumps(dict(rows=rows, profiling=False,
            numerical_compilation=True, replay_compilation=False,
            historical_fast_compatibility=True,
            scope='32-worker SVE512 compact transposed FP32 GEMV'), indent=2)+'\n')
        print('DEFAULT_CHOICE_JIT_PASS 30 layouts, six automatic contracts and explicit overrides', flush=True)

    def test_graphs_keep_root_geometry_and_guards(self):
        from aks.native_support import NativeSupport, export_native_support
        bundle = ChoiceBundle(self.fixtures/'llvm-strict-1024x1024')
        support = NativeSupport(export_native_support(self.root/'support', compiler=self.compiler))
        with bundle.create_pool(cpus=self.cpus, native_support=support) as pool, self.forbidden():
            choice = bundle.load(pool=pool)
            a, x, expected = inputs(1024, 1024, 'C')
            names = tuple(n.attr('name') for n in choice.kernel.inputs)
            factories = (
                lambda calls, **kw: pool.prepare_sequence(calls, **kw),
                lambda calls, **kw: pool.prepare_stages([[c] for c in calls], policies=['caller']*len(calls), **kw),
                lambda calls, **kw: pool.prepare_graph(calls, **kw),
                lambda calls, **kw: pool.prepare_graph(calls, policy='ready', **kw))
            for mode in ('python', 'native'):
                for factory in factories:
                    call = choice.prepare(**dict(zip(names, (a, x))), buffer_checks=mode,
                                          dispatch='native' if mode == 'native' else 'ctypes')
                    consumer = choice.prepare(**dict(zip(names, (a, call.outputs[0]))), buffer_checks=mode,
                                              dispatch=call.dispatch)
                    options = dict(buffer_checks=mode, dispatch=call.dispatch)
                    graph = factory((call, consumer), **options)
                    for converted in graph.calls:
                        self.assertIs(converted.executable, choice.branches[-1])
                        self.assertIs(converted._batch.pool, pool)
                        self.assertIn(converted._guard._lock, (call._guard._lock, consumer._guard._lock))
                    self.assertIs(call.executable, choice.branches[0])
                    with patch.object(StrideChoice, 'select', side_effect=AssertionError('graph selected')):
                        graph()
                        np.testing.assert_array_equal(call.outputs[0], expected)
                        reference = np.sum(a.astype('f8')*expected.astype('f8'), axis=0).reshape(1024, 1)
                        np.testing.assert_array_equal(consumer.outputs[0], reference)
                    with call._guard._claim():
                        with self.assertRaisesRegex(RuntimeError, 'already in use'): graph()
                    old = a.strides
                    a.strides = old[::-1]
                    try:
                        with self.assertRaisesRegex(ValueError, 'metadata changed'): factory((call,), **options)
                        with self.assertRaisesRegex(ValueError, 'metadata changed'): graph()
                    finally:
                        a.strides = old
                    repeated = factory((call, call), **options)
                    repeated()
                    np.testing.assert_array_equal(call.outputs[0], expected)
                    call()
                    np.testing.assert_array_equal(call.outputs[0], expected)
            view = choice.branches[0].pool
            ordinary = choice.branches[0].prepare_launch(**dict(zip(names, (a, x))))
            for factory in factories:
                with self.assertRaisesRegex(ValueError, 'same pool'): factory((ordinary,))
            view.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'): pool.prepare_graph((call,))
        print('DEFAULT_CHOICE_GRAPH_PASS eight paths, dependencies, repeats, metadata, shared guards', flush=True)

    def test_fresh_source_builds_without_tuning(self):
        from aks.pool import NativePool
        rows = []
        with NativePool(32, cpus=self.cpus, compiler=self.compiler) as pool, ExitStack() as forbidden:
            for name in ('aks.auto_schedule.tune', 'aks.auto_schedule.tune_cached',
                         'aks.source_tuning.tune_source', 'aks.tuning.tune',
                         'aks.native_timing.NativeTimer.measure'):
                forbidden.enter_context(patch(name, side_effect=AssertionError('unexpected profiling: '+name)))
            for backend in ('llvm', 'c'):
                for k, m, admitted in ((769, 641, False), (769, 769, True), (2049, 257, True)):
                    with jit(transposed_matvec, compiler=self.compiler, backend=backend, pool=pool) as fn:
                        a, x, expected = inputs(k, m, 'C')
                        with patch.object(self.compiler, '_build_artifact', wraps=self.compiler._build_artifact) as build:
                            compiled = fn.compile(a, x)
                            self.assertGreater(build.call_count, 0)
                        self.assertEqual(compiled.schedule.math_mode, 'fast')
                        self.assertEqual(type(compiled.executable) is ChoiceExecutable, admitted)
                        choice = compiled.executable
                        if admitted:
                            self.assertIs(choice.pool, pool)
                            self.assertLess(choice.branches[0].schedule.threads, choice.branches[1].schedule.threads)
                        else:
                            self.assertEqual(compiled.schedule.threads, 1)
                        for layout in ('C', 'F', 'negative_k', 'negative_output', 'strided'):
                            a, x, expected = inputs(k, m, layout)
                            with compiled.prepare(a, x) as prepared:
                                selected = choice.branches[0 if layout == 'C' else 1] if admitted else choice
                                self.assertIs(prepared.native_call.executable, selected)
                                np.testing.assert_array_equal(prepared(), expected)
                            rows.append(dict(backend=backend, shape=[k, m], layout=layout))
                        exported = compiled.export(self.root/f'fresh-{backend}-{k}x{m}')
                        with patch.object(Compiler, 'build', side_effect=AssertionError('reload built code')), \
                                patch.object(Compiler, 'compile', side_effect=AssertionError('reload compiled code')):
                            with load_function(exported, pool=pool if admitted else None) as loaded:
                                for layout in ('C', 'F', 'strided'):
                                    a, x, expected = inputs(k, m, layout)
                                    np.testing.assert_array_equal(loaded(a, x), expected)
        self.assertEqual(len(rows), 30)
        (self.root/'fresh.json').write_text(json.dumps(dict(rows=rows, profiling=False,
            new_source_builds=6, exported_reload=True), indent=2)+'\n')
        print('DEFAULT_CHOICE_FRESH_PASS six source builds, 30 layouts and compiler-free reload', flush=True)


if __name__ == '__main__': unittest.main(verbosity=2)
