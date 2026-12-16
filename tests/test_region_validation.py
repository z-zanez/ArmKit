"""Internal memoization preserves validation, public identity and lifetime."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import json
import unittest
from unittest.mock import patch

from aks import Kernel, constant_table, for_loop, input_tensor
from aks import control_flow as flow
from aks import region_validation as reuse
from aks.compilation_reuse import compilation_scope
from test_auto_schedule import offline_compiler, TARGET
from aks import Schedule


def large_graph():
    x = input_tensor('x', (), 'f32')
    def body(i, *states):
        table = constant_table(tuple(float(j) / 128 for j in range(40000)))
        increment = table.sum() * 1.e-8
        return tuple(value + increment + float(n) for n, value in enumerate(states))
    return Kernel('large_regions', for_loop(2, (x,) * 8, body))


class RegionValidationTests(unittest.TestCase):
    def test_transformed_region_does_not_reuse_original_canonical_text(self):
        value = input_tensor('value', (3,), 'f32')
        original = Kernel('body', value + 1.)
        transformed = Kernel('body', value + 2.)
        text = original.to_json(include_sources=False)
        with reuse.validation_scope():
            self.assertEqual(flow._canonical_region(original, text), text)
            self.assertEqual(flow._canonical_region(transformed, text),
                             transformed.to_json(include_sources=False))
            self.assertEqual(flow._canonical_region(original, text), text)

    def test_large_graph_identity_and_internal_hits(self):
        with patch.object(flow, 'memoize', lambda kind, keys, build: build()):
            baseline = large_graph().to_json(compact=True)
        with reuse.validation_scope() as scope:
            graph = large_graph()
            self.assertEqual(graph.to_json(compact=True), baseline)
            self.assertGreater(scope.hits, 8)
            self.assertGreater(scope.retained_bytes, 0)
            self.assertLessEqual(scope.retained_bytes, reuse._LIMIT_BYTES)
            text = graph.outputs[0].attr('body')
            self.assertGreater(len(text), 262144)
            first = flow._validated_region(text)
            self.assertIs(first, flow._validated_region(text))
            a, b = flow.regions(graph.outputs[0]), flow.regions(graph.outputs[0])
            self.assertIsNot(a[0][1], b[0][1])
            self.assertIsNot(a[0][1].inputs[0], b[0][1].inputs[0])
        self.assertFalse(scope.active)
        self.assertEqual(scope.values, {})
        self.assertEqual(scope.retained_bytes, 0)

    def test_traversal_reuses_validation_but_not_graph_identity(self):
        x = input_tensor('x', (3,), 'f32')
        graph = Kernel('region_copy', for_loop(3, (x, x + 1.),
                       lambda i, a, b: (b + 1., a + b)))
        node = graph.outputs[0]
        # Reproduce the preceding traversal, including its source-map handling.
        expected = Kernel.from_json(node.attr('body'))
        source = dict(node.source.regions).get('body')
        if source is not None:
            expected = expected.with_sources(json.loads(source))
        with reuse.validation_scope():
            template = (flow._validated_region_sources(node.attr('body'), source)
                        if source is not None else flow._validated_region(node.attr('body')))
            # Materialize a node-bearing cached property on the template.
            tuple(template.semantic_nodes)
            with patch.object(Kernel, 'from_json', side_effect=AssertionError('reparsed')):
                first = flow.regions(node)[0][1]
                second = flow.regions(node)[0][1]
            self.assertEqual(first.to_json(), expected.to_json())
            self.assertEqual(second.to_json(), expected.to_json())
            self.assertFalse(set(first.nodes) & set(second.nodes))
            self.assertFalse(set(first.nodes) & set(template.nodes))
            self.assertEqual(set(first.__dict__), {'name', 'nodes', 'inputs', 'outputs', 'locations'})
            for copied in (first, second):
                owned = set(copied.nodes)
                self.assertTrue(all(set(n.args) <= owned for n in copied.nodes))
                self.assertTrue(set(copied.inputs + copied.outputs) <= owned)
            # A public import still validates and produces independent nodes.
            imported = Kernel.from_json(first.to_json())
            self.assertFalse(set(imported.nodes) & set(first.nodes))

    def test_fresh_copy_preserves_c_and_llvm_emission(self):
        compiler = offline_compiler()
        x = input_tensor('x', (3,), 'f32')
        graph = Kernel('region_emission', for_loop(2, (x, x + 1.),
                       lambda i, a, b: (b + 1., a + b)))
        for backend in ('c', 'llvm'):
            with patch.object(flow, '_copy_validated_region',
                              lambda region: Kernel.from_json(region.to_json())):
                expected = compiler._source(graph, backend, Schedule(), TARGET)
            actual = compiler._source(graph, backend, Schedule(), TARGET)
            self.assertEqual(actual, expected)

    def test_invalid_region_not_admitted_after_hit(self):
        graph = Kernel('small', input_tensor('x', (), 'f32') + 1.)
        text = graph.to_json()
        with reuse.validation_scope() as scope:
            reuse.memoize('validated', (text,), lambda: Kernel.from_json(text))
            bad = json.loads(text)
            bad['nodes'][-1]['args'] = [100000, 1]
            for _ in range(2):
                with self.assertRaises(ValueError):
                    reuse.memoize('validated', (json.dumps(bad),), lambda: Kernel.from_json(json.dumps(bad)))
            self.assertEqual(len(scope.values), 1)

    def test_capacity_exception_and_thread_boundaries(self):
        with patch.object(reuse, '_LIMIT_BYTES', 2048), patch.object(reuse, '_LIMIT_ENTRIES', 2):
            with reuse.validation_scope() as scope:
                for i in range(5):
                    reuse.memoize('text', (str(i),), lambda: 'x' * 100)
                self.assertLessEqual(len(scope.values), 2)
                self.assertLessEqual(scope.retained_bytes, 2048)
                size = len(scope.values)
                reuse.memoize('large', ('big',), lambda: 'x' * 10000)
                self.assertEqual(len(scope.values), size)
                with reuse.validation_scope() as nested:
                    self.assertIs(nested, scope)
                ctx = copy_context()
                def child():
                    with reuse.validation_scope() as local:
                        self.assertIsNot(local, scope)
                        reuse.memoize('text', ('thread',), lambda: 'new')
                        return local
                with ThreadPoolExecutor(max_workers=1) as workers:
                    local = workers.submit(ctx.run, child).result()
                self.assertFalse(local.active)
            self.assertFalse(scope.values)
        with self.assertRaisesRegex(RuntimeError, 'sentinel'):
            with reuse.validation_scope() as failed:
                reuse.memoize('text', ('failure',), lambda: 'retained')
                raise RuntimeError('sentinel')
        self.assertFalse(failed.active)
        self.assertFalse(failed.values)

    def test_compilation_scope_is_live_and_sources_unchanged(self):
        compiler = offline_compiler()
        x = input_tensor('x', (3,), 'f32')
        graph = Kernel('loop', for_loop(2, (x, x + 1.), lambda i, a, b: (b + 1., a + b)))
        for backend in ('llvm', 'c'):
            with patch.object(flow, 'memoize', lambda kind, keys, build: build()):
                expected = compiler._source(graph, backend, Schedule(), TARGET)
            with compilation_scope(compiler):
                scope = reuse._ACTIVE.get()
                self.assertTrue(scope.active)
                actual = compiler._source(graph, backend, Schedule(), TARGET)
                self.assertEqual(actual, expected)
            self.assertFalse(scope.active)


if __name__ == '__main__':
    unittest.main()
