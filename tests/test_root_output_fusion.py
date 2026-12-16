import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aks import Kernel, input_tensor
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.output_fusion import output_groups, root_output_groups
from aks.transforms import common_subexpressions
from test_loop_invariants import program_for
from test_output_fusion import traversals


def indices(groups):
    return tuple(tuple(index for index, _ in group) for group in groups)


def graph_for(shape=(3, 67), operation='exp'):
    value = input_tensor('value', shape)
    other = input_tensor('other', shape)
    shared = (value * .125 + 1) ** 1.5 if operation == 'pow' else getattr(value * .125 + 1, operation)()
    return common_subexpressions(Kernel('separated_outputs', (shared + 1, other * 2, shared * 3)))


class RootOutputFusionTests(unittest.TestCase):
    def test_preserves_public_positions_and_internal_ordered_planner(self):
        graph = graph_for()
        self.assertEqual(indices(output_groups(graph.outputs, {})), ((0,), (1,), (2,)))
        groups = root_output_groups(graph.outputs, {})
        self.assertEqual(indices(groups), ((0, 1, 2),))
        for group in groups:
            for index, node in group:
                self.assertIs(node, graph.outputs[index])

    def test_checks_indexed_reads_and_effects_are_barriers(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        value = input_tensor('value', (19,))
        other = input_tensor('other', (19,))
        shared = value.exp()
        token = assertion(as_tensor(0, 'i32'), as_tensor(True, 'bool'), 'check', 'root-test')
        integer = input_tensor('integer', (19,), 'i32')
        for barrier in (after(token, other), other[::-1], integer // 2):
            graph = common_subexpressions(Kernel('barrier', (shared + 1, barrier, shared * 3)))
            self.assertEqual(indices(root_output_groups(graph.outputs, {})), ((0,), (1,), (2,)))

    def test_shapes_and_strategies_are_respected(self):
        graph = graph_for()
        strategies = ('first', 'first', 'last')
        self.assertEqual(indices(root_output_groups(graph.outputs, {}, strategies)), ((0,), (1,), (2,)))
        value = input_tensor('value', (19,))
        shared = value.exp()
        graph = common_subexpressions(Kernel('shapes', (shared, shared.reshape((1, 19)))))
        self.assertEqual(indices(root_output_groups(graph.outputs, {})), ((0,), (1,)))

    def test_bounded_output_count_and_frontier(self):
        value = input_tensor('value', (19,))
        shared = value.exp()
        other = input_tensor('other', (19,))
        outputs = tuple(node for count in range(12) for node in (shared + count, other * (count + 1)))
        graph = common_subexpressions(Kernel('bounded', outputs))
        groups = root_output_groups(graph.outputs, {})
        self.assertTrue(all(len(group) <= 8 for group in groups))
        self.assertEqual(sorted(index for group in groups for index, _ in group), list(range(24)))
        outputs = tuple(input_tensor('input' + str(count), (19,)).exp() for count in range(33))
        self.assertEqual(root_output_groups(outputs, {}), output_groups(outputs, {}))
        parts = [input_tensor('wide' + str(count), (19,)).exp() for count in range(17)]
        left, right = parts[0], parts[0] * 2
        for part in parts[1:]:
            left, right = left + part, right + part * 2
        graph = common_subexpressions(Kernel('pressure', (left, other, right)))
        self.assertEqual(indices(root_output_groups(graph.outputs, {})), ((0,), (1,), (2,)))

    def test_removes_traversal_without_changing_workspace(self):
        from llvmlite import binding
        for engine in ('scalar', 'sve'):
            for operation in ('exp', 'log', 'tanh', 'pow'):
                graph = graph_for(operation=operation)
                candidate = program_for(graph, engine)
                with patch('aks.output_fusion.root_output_groups', output_groups):
                    baseline = program_for(graph, engine)
                self.assertLess(traversals(candidate.body), traversals(baseline.body))
                self.assertEqual(candidate.workspace_bytes, baseline.workspace_bytes)
                emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (VectorCEmitter, VectorLLVMEmitter)
                emitters[0]().emit(candidate)
                binding.parse_assembly(emitters[1]().emit(candidate)).verify()

    def test_existing_adjacent_or_unrelated_sources_are_unchanged(self):
        value = input_tensor('value', (3, 67))
        other = input_tensor('other', (3, 67))
        shared = value.exp()
        for outputs in ((shared + 1, shared * 2), (value + 1, other * 2), (shared,)):
            graph = Kernel('unchanged', outputs)
            for engine in ('scalar', 'sve'):
                candidate = program_for(graph, engine)
                with patch('aks.output_fusion.root_output_groups', output_groups):
                    baseline = program_for(graph, engine)
                emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (VectorCEmitter, VectorLLVMEmitter)
                for emitter in emitters:
                    self.assertEqual(emitter().emit(candidate), emitter().emit(baseline))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native execution required')
class NativeRootOutputFusionTests(unittest.TestCase):
    def test_special_values_mixed_outputs_guards_and_aliases(self):
        import numpy as np
        from aks import Schedule
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty

        with tempfile.TemporaryDirectory() as directory:
            compiler = Compiler(cache_dir=Path(directory) / 'cache')
            for backend in ('c', 'llvm'):
                for operation in ('exp', 'log', 'tanh', 'pow'):
                    graph = graph_for(operation=operation)
                    schedule = Schedule(matrix_engine='sve', tile=(2, 32, 1), output_layout='strided')
                    with patch('aks.output_fusion.root_output_groups', output_groups):
                        baseline = compiler.build(graph, schedule=schedule, backend=backend)
                    candidate = compiler.build(graph, schedule=schedule, backend=backend)
                    value = guarded_copy(np.linspace(.125, 2, 201, dtype='f4').reshape(3, 67)[:, ::-1])
                    other = guarded_copy(np.linspace(-1, 1, 201, dtype='f4').reshape(3, 67))
                    owners = [np.full((3, 134), 47, 'f4') for _ in graph.outputs]
                    outputs = tuple(owner[:, ::-2] for owner in owners)
                    scratch = guarded_empty((candidate.workspace_bytes,), 'u1')
                    call = candidate.prepare(value=value.array, other=other.array, outputs=outputs, workspace=scratch.array)
                    for exceptional in (0., np.inf, -np.inf, np.nan, 720., -840.):
                        value.array[:, ::17] = exceptional
                        with np.errstate(all='ignore'):
                            expected = graph.interpret(value=value.array, other=other.array)
                            before = baseline(value=value.array, other=other.array)
                            after = call()
                        for result, previous, reference in zip(after, before, expected):
                            np.testing.assert_array_equal(result, previous)
                            np.testing.assert_allclose(result, reference, rtol=4e-5, atol=4e-6)
                        for owner in owners:
                            np.testing.assert_array_equal(owner[:, ::2], 47)
                        for guard in (value, other, scratch):
                            guard.check()
                    with self.assertRaises(ValueError):
                        candidate.prepare(value=value.array, other=other.array, outputs=(value.array, outputs[1], outputs[2]))
                    with self.assertRaises(ValueError):
                        candidate.prepare(value=value.array, other=other.array, outputs=(outputs[0],) * 3)

                value = input_tensor('value', (3, 67))
                other = input_tensor('other', (3, 67))
                shared = value.tanh()
                graph = Kernel('mixed_positions', (shared + 1, other * 2, shared > 0, shared.cast('f16')))
                executable = compiler.build(graph, backend=backend, schedule=Schedule(matrix_engine='sve', tile=(2, 32, 1)))
                arrays = dict(value=np.linspace(-1, 1, 201, dtype='f4').reshape(3, 67), other=np.ones((3, 67), 'f4'))
                for actual, expected in zip(executable(**arrays), graph.interpret(**arrays)):
                    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-5)
