import unittest
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
from aks import Kernel, input_tensor
from aks.transforms import common_subexpressions


def rebuilding_cse(kernel):
    """Pre-optimization reference: rebuild every canonical node and graph."""
    from aks.ir import Tensor
    from aks.types import serialize_value
    from aks.diagnostics import EMPTY_SOURCE
    table, mapping, sources = {}, {}, {}
    for node in kernel.nodes:
        args = tuple(mapping[a] for a in node.args)
        key = (node.op, node.type, args, json.dumps(serialize_value(dict(node.attrs)), sort_keys=True))
        if node.op.startswith('memory_'):
            key = (key, node)
        if key not in table:
            table[key] = Tensor(node.op, node.type, args, node.attrs, source=EMPTY_SOURCE)
        mapping[node] = table[key]
        canonical = table[key]
        sources[canonical] = sources.get(canonical, EMPTY_SOURCE).merge(node.source)
    annotated = {}
    for node in table.values():
        annotated[node] = Tensor(node.op, node.type, tuple(annotated[a] for a in node.args), node.attrs,
                                 source=sources[node])
    return Kernel(kernel.name, tuple(annotated[mapping[n]] for n in kernel.outputs), locations=kernel.locations)


@contextmanager
def rebuilding_cse_scope(implementation=rebuilding_cse):
    with ExitStack() as scope:
        for module in ('transforms', 'arm', 'composition', 'preparation', 'sme_batch'):
            scope.enter_context(patch('aks.' + module + '.common_subexpressions', implementation))
        yield


class TransformTests(unittest.TestCase):
    def test_common_expression_elimination(self):
        a = input_tensor("a", (3,))
        kernel = Kernel("cse", (a + 1) * (a + 1))
        result = common_subexpressions(kernel)
        self.assertLess(len(result.nodes), len(kernel.nodes))
        self.assertIs(result.outputs[0].args[0], result.outputs[0].args[1])
        x = np.arange(3, dtype=np.float32)
        np.testing.assert_array_equal(kernel.interpret(a=x)[0], result.interpret(a=x)[0])

    def test_no_unsound_nan_folding(self):
        a = input_tensor("a", (1,))
        result = common_subexpressions(Kernel("nan", a * 0))
        self.assertEqual(result.outputs[0].op, "mul")
        self.assertTrue(np.isnan(result.interpret(a=np.array([np.nan], np.float32))[0][0]))

    def test_noop_and_unaffected_nodes_are_reused_without_mutation(self):
        x = input_tensor('x', (7,))
        plain = Kernel('plain', (x.tanh(), x * 2))
        before = plain.to_json()
        self.assertIs(common_subexpressions(plain), plain)
        self.assertEqual(plain.to_json(), before)
        left, right = x + 1, x + 1
        untouched = x.log()
        graph = Kernel('partial', (left * right, untouched))
        before = graph.to_json()
        result = common_subexpressions(graph)
        self.assertEqual(result.to_json(), rebuilding_cse(graph).to_json())
        self.assertIs(result.inputs[0], x)
        self.assertIs(result.outputs[1], untouched)
        self.assertIs(result.outputs[0].args[0], left)
        self.assertIs(result.outputs[0].args[0], result.outputs[0].args[1])
        self.assertIs(common_subexpressions(result), result)
        self.assertEqual(graph.to_json(), before)

    def test_source_merges_copy_only_changed_nodes_and_keep_locations(self):
        from aks.diagnostics import SourceInfo, SourceSpan
        x = input_tensor('x', (7,))
        source = lambda line: SourceInfo((SourceSpan('graph.py', line, 1, 'f', 'x + 1'),))
        left, right = replace(x + 1, source=source(10)), replace(x + 1, source=source(20))
        graph = Kernel('locations', (left, right))
        before = graph.to_json()
        result = common_subexpressions(graph)
        self.assertEqual(result.to_json(), rebuilding_cse(graph).to_json())
        self.assertIs(result.outputs[0], result.outputs[1])
        self.assertIsNot(result.outputs[0], left)
        self.assertEqual(tuple(s.line for s in result.outputs[0].source.locations), (10, 20))
        self.assertEqual(graph.to_json(), before)
        self.assertIs(common_subexpressions(result), result)

    def test_nested_regions_effects_and_special_constants_match_reference(self):
        from test_source_maps import source_mapped_duplicate_regions, source_mapped_loops
        from test_source_memory import effectful_regions
        from aks.ir import as_tensor
        x = input_tensor('x', (3, 19))
        graphs = [source_mapped_duplicate_regions.trace(x, input_tensor('flag', (), 'bool')),
                  source_mapped_loops.trace(x, input_tensor('count', (), 'i32'))]
        graphs += [effectful_regions(kind) for kind in ('conditional', 'loop', 'while')]
        graphs.append(Kernel('zeros', (x + as_tensor(0., 'f32'), x + as_tensor(-0., 'f32'))))
        for graph in graphs:
            before = graph.to_json()
            result = common_subexpressions(graph)
            self.assertEqual(result.to_json(), rebuilding_cse(graph).to_json())
            self.assertEqual(graph.to_json(), before)
            self.assertIs(common_subexpressions(result), result)

    def test_both_emitters_keep_exact_sources_flags_and_metadata(self):
        from aks import Schedule
        from test_auto_schedule import TARGET, offline_compiler
        from test_source_maps import source_mapped_duplicate_regions, source_mapped_loops
        from test_stage_source_reuse import fixture
        from aks.shared_launch import shared_source_records
        compiler = offline_compiler()
        x = input_tensor('x', (3, 19))
        graphs = (Kernel('duplicate', ((x + 1) * (x + 1), x.exp())),
                  source_mapped_duplicate_regions.trace(x, input_tensor('flag', (), 'bool')),
                  source_mapped_loops.trace(x, input_tensor('count', (), 'i32')))
        for backend in ('c', 'llvm'):
            for graph in graphs:
                for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(2, 32, 1))):
                    with rebuilding_cse_scope():
                        expected = compiler._source(graph, backend, schedule, TARGET)
                    self.assertEqual(compiler._source(graph, backend, schedule, TARGET), expected)
            graph, schedule, _ = fixture(split=2)
            with rebuilding_cse_scope():
                expected_plan, expected_sources = shared_source_records(compiler, graph, backend, schedule, TARGET)
            plan, sources = shared_source_records(compiler, graph, backend, schedule, TARGET)
            self.assertEqual(sources, expected_sources)
            self.assertEqual(plan.plan.to_dict(), expected_plan.plan.to_dict())


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeCanonicalizationTests(unittest.TestCase):
    def test_same_binaries_and_changed_input_replay(self):
        from aks import Schedule
        from aks.runtime import Compiler
        from test_source_maps import source_mapped_duplicate_regions, source_mapped_loops
        x = input_tensor('x', (3, 19))
        graphs = (Kernel('duplicate', ((x + 1) * (x + 1), x.exp())),
                  source_mapped_duplicate_regions.trace(x, input_tensor('flag', (), 'bool')),
                  source_mapped_loops.trace(x, input_tensor('count', (), 'i32')))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'canonicalization'
            compiler = Compiler(cache_dir=root / 'cache')
            for backend in ('c', 'llvm'):
                for graph in graphs:
                    for engine in ('scalar', 'sve'):
                        schedule = Schedule() if engine == 'scalar' else Schedule(matrix_engine='sve', tile=(2, 32, 1))
                        with rebuilding_cse_scope():
                            control = compiler.build(graph, backend=backend, schedule=schedule)
                        candidate = compiler.build(graph, backend=backend, schedule=schedule)
                        self.assertEqual(control.metadata, candidate.metadata)
                        self.assertEqual(control.library, candidate.library)
                        arrays = {'x': np.linspace(-.5, .5, 57, dtype='f4').reshape(3, 19)}
                        if any(n.attr('name') == 'flag' for n in graph.inputs):
                            arrays['flag'] = np.array(True)
                        if any(n.attr('name') == 'count' for n in graph.inputs):
                            arrays['count'] = np.array(3, dtype='i4')
                        calls = [e.native(compiler).prepare(**arrays) for e in (control, candidate)]
                        for replay in range(2):
                            if replay:
                                arrays['x'] *= .5
                                if 'flag' in arrays:
                                    arrays['flag'][...] = False
                                if 'count' in arrays:
                                    arrays['count'][...] = 0
                            expected = graph.interpret(**arrays)
                            for call in calls:
                                for actual, reference in zip(call(), expected):
                                    np.testing.assert_allclose(actual, reference, rtol=3e-5, atol=1e-6)
                            for before, after in zip(calls[0](), calls[1]()):
                                np.testing.assert_array_equal(before, after)
                        print('CANONICALIZATION_NATIVE_PASS', backend, graph.name, engine,
                              candidate.metadata['library_sha256'], flush=True)


if __name__ == "__main__": unittest.main()
