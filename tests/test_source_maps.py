import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, format_diagnostic, input_tensor, kernel
from aks.arm import lower_sme, lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.control_flow import regions
from aks.lowering import lower
from aks.partition import partition
from aks.transforms import common_subexpressions


@kernel
def source_mapped_helper(x):
    return x.tanh()


@kernel
def source_mapped_branch(x, flag):
    if flag:
        result = source_mapped_helper(x)
    else:
        result = x + 1
    return result


@kernel
def source_mapped_reshape(x):
    return x.reshape(3, 5)


@kernel
def source_mapped_shape_branch(x, flag):
    if flag:
        return source_mapped_reshape(x)
    return source_mapped_reshape(x) + 1


@kernel
def source_mapped_duplicate(x):
    first = x + 1
    second = x + 1
    return first * second


@kernel
def source_mapped_region(x, flag):
    if flag:
        return x + 1
    return x - 1


@kernel
def source_mapped_duplicate_regions(x, flag):
    first = source_mapped_region(x, flag)
    second = source_mapped_region(x, flag)
    return first + second


@kernel
def source_mapped_scan(x):
    return x.cumsum(0)


@kernel
def source_mapped_loops(x, count):
    state = x
    for i in range(count):
        state = state * .5 + .25
    steps = 0
    while state.abs().max(1).max() > 1 and steps < 16:
        state = state * .5
        steps += 1
    return state, steps


@kernel
def source_mapped_matmul(x, rhs):
    return (x @ rhs) + 1


def stripped(graph):
    return Kernel.from_json(graph.to_json(include_sources=False))


def relocated(graph):
    source = graph.source_map
    def rewrite(mapping):
        for span in mapping['locations']:
            span['filename'], span['line'] = '/relocated/source.py', span['line'] + 100
        provenances = mapping['sources'] if mapping['version'] == 2 else [e['source'] for e in mapping['nodes']]
        for provenance in provenances:
            for span in provenance['locations']:
                span['filename'], span['line'] = '/relocated/source.py', span['line'] + 100
            for region in provenance['regions'].values(): rewrite(region)
    rewrite(source)
    return graph.with_sources(source)


class SourceMapTests(unittest.TestCase):
    def test_diagnostic_example_tracks_supported_lowering(self):
        import contextlib
        import io
        from examples.source_diagnostics import main
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main()
        self.assertIn('SOURCE_DIAGNOSTICS_PASS', output.getvalue())

    def test_roundtrip_specialization_and_semantic_identity(self):
        graph = source_mapped_loops.trace(input_tensor('x', ('B', 'N')), input_tensor('count', (), 'i32'))
        restored = Kernel.from_json(graph.to_json())
        self.assertEqual(restored.source_map, graph.source_map)
        self.assertEqual(restored.to_json(), graph.to_json())
        self.assertEqual(restored.digest, stripped(graph).digest)
        self.assertFalse(stripped(graph).has_sources)
        concrete = restored.specialize({'B': 3, 'N': 19})
        self.assertTrue(concrete.locations)
        for op in ('loop_result', 'while_result'):
            node = next(n for n in concrete.nodes if n.op == op)
            self.assertTrue(node.source.locations)
            for _, region in regions(node):
                self.assertTrue(region.has_sources)
                self.assertTrue(region.is_concrete)
        values = np.arange(57, dtype='f4').reshape(3, 19)
        for actual, expected in zip(concrete.interpret(x=values, count=np.array(3, 'i4')),
                                    stripped(concrete).interpret(x=values, count=np.array(3, 'i4'))):
            np.testing.assert_array_equal(actual, expected)

    def test_helper_error_points_to_inner_operation(self):
        graph = source_mapped_branch.trace(input_tensor('x', (3, 19), 'f16'), input_tensor('flag', (), 'bool'))
        graph = common_subexpressions(Kernel.from_json(graph.to_json()))
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        with self.assertRaisesRegex(NotImplementedError, 'tanh') as caught:
            lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, 16, 1)), target)
        diagnostic = caught.exception.aks_diagnostic
        self.assertEqual(diagnostic.phase, 'lowering')
        self.assertEqual(diagnostic.operation, 'tanh')
        self.assertEqual(diagnostic.locations[-1].function, 'source_mapped_helper')
        self.assertIn('x.tanh()', diagnostic.locations[-1].text)
        self.assertTrue(any(s.function == 'source_mapped_branch' for s in diagnostic.locations))
        self.assertIn('test_source_maps.py:', format_diagnostic(caught.exception))
        with self.assertRaises(NotImplementedError) as plain:
            lower_sve(stripped(graph), Schedule(matrix_engine='sve', tile=(1, 16, 1)), target)
        self.assertFalse(hasattr(plain.exception, 'aks_diagnostic'))

    def test_specialization_and_binding_errors(self):
        graph = source_mapped_shape_branch.trace(input_tensor('x', ('M', 'N')), input_tensor('flag', (), 'bool'))
        with self.assertRaises(ValueError) as caught:
            Kernel.from_json(graph.to_json()).specialize({'M': 2, 'N': 7})
        diagnostic = caught.exception.aks_diagnostic
        self.assertEqual(diagnostic.phase, 'specialization')
        self.assertEqual(diagnostic.operation, 'reshape')
        self.assertEqual(diagnostic.locations[-1].function, 'source_mapped_reshape')
        with self.assertRaises(ValueError) as caught: graph.bind({'x': np.ones((3, 5), 'f4')})
        self.assertEqual(caught.exception.aks_diagnostic.phase, 'input binding')
        self.assertEqual(caught.exception.aks_diagnostic.locations[-1].function, graph.name)

    def test_cse_retains_all_origins_and_nested_region_maps(self):
        x, flag = input_tensor('x', (3, 19)), input_tensor('flag', (), 'bool')
        graph = common_subexpressions(source_mapped_duplicate.trace(x))
        additions = [n for n in graph.nodes if n.op == 'add']
        self.assertEqual(len(additions), 1)
        texts = {s.text.strip() for s in additions[0].source.locations}
        self.assertIn('first = x + 1', texts)
        self.assertIn('second = x + 1', texts)
        nested = common_subexpressions(source_mapped_duplicate_regions.trace(x, flag))
        branches = [n for n in nested.nodes if n.op == 'conditional_result']
        self.assertEqual(len(branches), 1)
        self.assertEqual(nested.source_map, Kernel.from_json(nested.to_json()).source_map)
        body = dict(regions(branches[0]))['true_body']
        locations = body.outputs[0].source.locations
        self.assertTrue(any('first = source_mapped_region' in s.text for s in locations))
        self.assertTrue(any('second = source_mapped_region' in s.text for s in locations))

    def test_partition_rewrite_and_dependency_diagnostic(self):
        x = input_tensor('x', (17, 19))
        graph = source_mapped_duplicate.trace(x)
        plan = partition(graph, Schedule(threads=2, task_rows=4))
        for task in plan.tasks:
            self.assertEqual(task.kernel.locations, graph.locations)
            self.assertEqual(task.kernel.outputs[0].source, graph.outputs[0].source)
            self.assertEqual(task.kernel.digest, stripped(task.kernel).digest)
        with self.assertRaisesRegex(NotImplementedError, 'scan dependency') as caught:
            partition(source_mapped_scan.trace(x), Schedule(threads=2))
        self.assertEqual(caught.exception.aks_diagnostic.operation, 'cumsum')
        self.assertIn('x.cumsum(0)', caught.exception.aks_diagnostic.locations[-1].text)

    def test_sources_do_not_change_generated_code(self):
        graph = source_mapped_loops.trace(input_tensor('x', (3, 19)), input_tensor('count', (), 'i32'))
        for emitter in (CEmitter, LLVMEmitter):
            self.assertEqual(emitter().emit(lower(graph)), emitter().emit(lower(stripped(graph))))
        for bits in (128, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = Schedule(matrix_engine='sve', tile=(1, bits // 32, 1))
            for emitter in (ArmCEmitter, ArmLLVMEmitter):
                self.assertEqual(emitter().emit(lower_sve(graph, schedule, target)),
                                 emitter().emit(lower_sve(stripped(graph), schedule, target)))
        matrix = source_mapped_matmul.trace(input_tensor('x', (17, 19)), input_tensor('rhs', (19, 33)))
        target = Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', 'sme-f32f32'), sve_bits=512, sme_bits=512)
        for emitter in (ArmCEmitter, ArmLLVMEmitter):
            schedule = Schedule(matrix_engine='sme')
            self.assertEqual(emitter().emit(lower_sme(matrix, schedule, target)),
                             emitter().emit(lower_sme(stripped(matrix), schedule, target)))

    def test_malformed_maps_are_rejected_without_file_access(self):
        graph = source_mapped_region.trace(input_tensor('x', (3, 19)), input_tensor('flag', (), 'bool'))
        record = graph.to_dict()
        mutations = []
        bad = copy.deepcopy(record); bad['source_map']['version'] = True; mutations.append(bad)
        bad = copy.deepcopy(record); bad['source_map']['nodes'][0]['index'] = -1; mutations.append(bad)
        bad = copy.deepcopy(record); bad['source_map']['nodes'].append(bad['source_map']['nodes'][0]); mutations.append(bad)
        bad = copy.deepcopy(record); bad['source_map']['locations'][0]['line'] = 0; mutations.append(bad)
        bad = copy.deepcopy(record); bad['source_map']['sources'][0]['regions']['missing'] = {}; mutations.append(bad)
        bad = copy.deepcopy(record)
        nested = next(source['regions'] for source in bad['source_map']['sources'] if source['regions'])
        next(iter(nested.values()))['nodes'][0]['index'] = 100000
        mutations.append(bad)
        for bad in mutations:
            with self.assertRaises((ValueError, TypeError)): Kernel.from_json(json.dumps(bad))
        located = graph.source_map
        located['locations'][0]['filename'] = '/does/not/exist/source.py'
        self.assertEqual(graph.with_sources(located).digest, graph.digest)

    def test_tuning_context_excludes_source_locations(self):
        from aks.tuning import _context
        graph = source_mapped_duplicate.trace(input_tensor('x', (3, 19)))
        compiler = SimpleNamespace(identity={'compiler': 'unused-fixture'})
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        inputs, outputs = {'x': np.ones((3, 19), 'f4')}, (np.empty((3, 19), 'f4'),)
        original = _context(compiler, target, None, graph, inputs, outputs, {})
        for candidate in (stripped(graph), relocated(graph)):
            self.assertEqual(original, _context(compiler, target, None, candidate, inputs, outputs, {}))

    def test_compiler_failure_has_definition_fallback(self):
        from aks.runtime import Compiler
        graph = source_mapped_duplicate.trace(input_tensor('x', (3, 19)))
        with tempfile.TemporaryDirectory() as directory:
            toolchain = SimpleNamespace(flags=(), identity=lambda: {'compiler': 'fixture-compiler'})
            compiler = Compiler(toolchain=toolchain, cache_dir=directory)
            with patch('aks.runtime.platform.system', return_value='Linux'), patch(
                    'aks.runtime.subprocess.run', return_value=SimpleNamespace(
                        returncode=1, stdout='', stderr='deliberate compiler rejection')):
                with self.assertRaisesRegex(RuntimeError, 'deliberate compiler rejection') as caught:
                    compiler.build(graph)
            self.assertEqual(caught.exception.aks_diagnostic.phase, 'compilation')
            self.assertEqual(caught.exception.aks_diagnostic.locations, graph.locations)
            self.assertIn('source_mapped_duplicate', format_diagnostic(caught.exception))

    def test_unicode_columns_and_diagnostic_context_cleanup(self):
        from aks import FrontendError
        from aks.diagnostics import current_source
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'unicode_fixture.py'
            text = "def unicode_position(x):\n    \u00e9 = 1; return x.cast('i8')\n"
            path.write_text(text, encoding='utf-8')
            namespace = {}
            exec(compile(text, str(path), 'exec'), namespace)
            function = kernel(namespace['unicode_position'])
            with self.assertRaises(FrontendError) as caught: function.trace(input_tensor('x', (3,)))
            self.assertEqual(caught.exception.offset, text.splitlines()[1].index('x.cast') + 1)
            self.assertEqual(caught.exception.lineno, 2)
        self.assertFalse(current_source())
        plain = Kernel('plain_after_error', input_tensor('x', (3,)) + 1)
        self.assertFalse(plain.has_sources)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeSourceMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'source-maps'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_cache_identity_bundle_and_prepared_replay(self):
        from aks import OperatorBundle, export_bundle
        graph = source_mapped_loops.trace(input_tensor('x', (3, 19)), input_tensor('count', (), 'i32'))
        values, count = np.arange(57, dtype='f4').reshape(3, 19), np.array(3, 'i4')
        for backend in ('llvm', 'c'):
            for engine in ('scalar', 'sve'):
                schedule = Schedule() if engine == 'scalar' else Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1))
                executable = self.compiler.build(graph, backend=backend, schedule=schedule)
                with patch('aks.runtime.subprocess.run', side_effect=AssertionError('cache reuse must not compile')) as invocation:
                    without = self.compiler.build(stripped(graph), backend=backend, schedule=schedule, target=self.target)
                    moved = self.compiler.build(relocated(graph), backend=backend, schedule=schedule, target=self.target)
                invocation.assert_not_called()
                self.assertEqual(executable.library, without.library)
                self.assertEqual(executable.library, moved.library)
                self.assertEqual(executable.metadata, without.metadata)
                self.assertNotIn('source_map', executable.metadata['metadata']['kernel'])
                path = self.root / ('bundle-' + backend + '-' + engine)
                export_bundle(executable, path)
                loaded = OperatorBundle(path).load()
                self.assertEqual(loaded.kernel.source_map, graph.source_map)
                prepared = loaded.prepare(x=values, count=count)
                for stop in (0, 3, 6):
                    count[...] = stop
                    expected, steps = values.copy(), 0
                    for _ in range(stop): expected = expected * .5 + .25
                    while np.max(np.abs(expected)) > 1 and steps < 16:
                        expected *= .5
                        steps += 1
                    actual, observed = prepared()
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(observed, steps)
                report = dict(status='passed', kernel=graph.name, engine=engine, backend=backend,
                              digest=graph.digest, library_sha256=executable.metadata['library_sha256'],
                              compiler_calls_on_reuse=invocation.call_count, replay_counts=[0, 3, 6],
                              bundle=path.name, source_map_sha256=hashlib.sha256(
                                  json.dumps(graph.source_map, sort_keys=True).encode()).hexdigest())
                (self.root / f'cache-{backend}-{engine}.json').write_text(json.dumps(report))

    def test_sme_source_cache_identity(self):
        graph = source_mapped_matmul.trace(input_tensor('x', (17, 19)), input_tensor('rhs', (19, 33)))
        x, rhs = np.ones((17, 19), 'f4'), np.ones((19, 33), 'f4')
        for backend in ('llvm', 'c'):
            schedule = Schedule(matrix_engine='sme')
            executable = self.compiler.build(graph, backend=backend, schedule=schedule)
            with patch('aks.runtime.subprocess.run', side_effect=AssertionError('cache reuse must not compile')) as invocation:
                plain = self.compiler.build(stripped(graph), backend=backend, schedule=schedule, target=self.target)
                moved = self.compiler.build(relocated(graph), backend=backend, schedule=schedule, target=self.target)
            invocation.assert_not_called()
            self.assertEqual(executable.library, plain.library)
            self.assertEqual(executable.library, moved.library)
            np.testing.assert_array_equal(executable(x=x, rhs=rhs)[0], np.full((17, 33), 20, 'f4'))
            report = dict(status='passed', kernel=graph.name, engine='sme', backend=backend,
                          digest=graph.digest, library_sha256=executable.metadata['library_sha256'],
                          compiler_calls_on_reuse=invocation.call_count)
            (self.root / f'cache-{backend}-sme.json').write_text(json.dumps(report))

    def test_parallel_bundle_preserves_task_sources(self):
        from aks import OperatorBundle, export_bundle
        from aks.pool import NativePool
        graph = source_mapped_duplicate.trace(input_tensor('x', (17, 19)))
        values = np.arange(323, dtype='f4').reshape(17, 19)
        schedule = Schedule(threads=2, task_rows=4)
        for backend in ('llvm', 'c'):
            with NativePool(2, compiler=self.compiler) as pool:
                executable = self.compiler.build(graph, backend=backend, schedule=schedule, pool=pool)
                path = self.root / ('parallel-bundle-' + backend)
                export_bundle(executable, path)
            bundle = OperatorBundle(path)
            with patch('subprocess.run', side_effect=AssertionError('AOT load must not compile')) as invocation:
                with bundle.create_pool() as pool:
                    loaded = bundle.load(pool=pool)
                    self.assertEqual(loaded.kernel.source_map, graph.source_map)
                    for task, child in zip(loaded.plan.tasks, loaded.children):
                        self.assertEqual(child.kernel.source_map, task.kernel.source_map)
                    np.testing.assert_array_equal(loaded.prepare_launch(x=values)()[0], (values + 1) ** 2)
                    report = dict(status='passed', kernel=graph.name, backend=backend, bundle=path.name,
                                  digest=graph.digest, compiler_calls_on_load=invocation.call_count,
                                  source_map_sha256=hashlib.sha256(json.dumps(graph.source_map, sort_keys=True).encode()).hexdigest(),
                                  tasks=[dict(digest=child.kernel.digest,
                                              library_sha256=child.metadata['library_sha256'],
                                              source_map=child.kernel.source_map,
                                              source_map_sha256=hashlib.sha256(json.dumps(
                                                  child.kernel.source_map, sort_keys=True).encode()).hexdigest())
                                         for child in loaded.children])
            invocation.assert_not_called()
            (self.root / f'parallel-{backend}.json').write_text(json.dumps(report))


if __name__ == '__main__': unittest.main()
