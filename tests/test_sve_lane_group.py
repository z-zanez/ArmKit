"""Grouped masked input reads preserve regions, masks and typed values."""
from unittest.mock import patch
from types import SimpleNamespace
import os
import unittest

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sve
from aks.sve_lane_group import _candidates, prime_lane_reads
from aks.transforms import common_subexpressions
from test_auto_schedule import TARGET, offline_compiler
from test_broadcast_reshape import fixture


def walk(body):
    return [ins for parent in body for ins in (parent, *walk(parent.body))]


class LaneReadGroupTests(unittest.TestCase):
    def test_groups_independent_reshape_reads_with_shared_lane_guard(self):
        graph = fixture('arithmetic')
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1))
        with patch('aks.sve_lane_group.prime_lane_reads', lambda *args: None):
            before = lower_sve(graph, schedule, TARGET)
        after = lower_sve(graph, schedule, TARGET)
        first, second = walk(before.body), walk(after.body)
        self.assertGreater(sum(i.op == 'arm_lane_predicate' for i in first),
                           sum(i.op == 'arm_lane_predicate' for i in second))
        groups = [i for i in second if i.op == 'reduce_group']
        self.assertTrue(groups)
        for group in groups:
            self.assertEqual(len(group.attrs['results']), 2)
            self.assertEqual(len(group.args), 2)
            self.assertEqual(group.attrs['extent'], TARGET.sve_bits // 32)
            self.assertEqual(sum(i.op == 'if_values' for i in group.body), 1)
        self.assertEqual(before.workspace_bytes, after.workspace_bytes)
        compiler = offline_compiler()
        for backend in ('c', 'llvm'):
            compiler._source(graph, backend, schedule, TARGET)

    def test_types_and_masks_use_existing_multi_state_lowering(self):
        for dtype in ('f16', 'bf16', 'f32', 'i8', 'u8', 'i32', 'bool'):
            # Use a target width that crosses the original row boundary.
            a, b = (input_tensor(name, (3, 8), dtype).reshape(4, 6) for name in ('a', 'b'))
            value = a & b if dtype == 'bool' else a + b
            graph = Kernel('typed_lane_reads', value)
            program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
            groups = [i for i in walk(program.body) if i.op == 'reduce_group']
            self.assertTrue(groups, dtype)
            self.assertTrue(all(len(i.attrs['accs']) == 2 for i in groups))
            compiler = offline_compiler()
            for backend in ('c', 'llvm'):
                compiler._source(graph, backend, Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)

    def test_cached_and_materialized_values_are_not_reevaluated(self):
        graph = common_subexpressions(fixture('arithmetic'))
        root = graph.outputs[0]
        leaves, visited = _candidates(root, 1)
        for state in ('materialized', 'region_values', 'row_cache_values'):
            for node in visited:
                lowerer = SimpleNamespace(materialized={}, region_values={}, row_cache_values={})
                getattr(lowerer, state)[node] = object()
                body = []
                prime_lane_reads(lowerer, root, (), 1, None, body, {})
                self.assertEqual(body, [])
        lowerer = SimpleNamespace(materialized={}, region_values={}, row_cache_values={},
                                  group_key=lambda node, indices, axis: node)
        body = []
        prime_lane_reads(lowerer, root, (), 1, None, body, {n: object() for n in leaves})
        self.assertEqual(body, [])

    def test_llvm_verification_and_aarch64_assembly(self):
        from llvmlite import binding
        from aks.arm_codegen import VectorLLVMEmitter
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for dtype in ('f16', 'bf16', 'f32', 'i8', 'u8', 'i32', 'bool'):
            nodes = [input_tensor('x' + str(i), (3, 8), dtype).reshape(4, 6) for i in range(4)]
            value = nodes[0]
            for node in nodes[1:]:
                value = value ^ node if dtype == 'bool' else value + node
            program = lower_sve(Kernel('typed_group', value),
                                Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
            module = binding.parse_assembly(VectorLLVMEmitter().emit(program))
            module.verify()
            self.assertIn('aks_kernel', machine.emit_assembly(module))

    def test_boundaries_and_register_budget(self):
        x = input_tensor('x', (3, 8))
        y = input_tensor('y', (8,))
        graph = common_subexpressions(Kernel('pair', (x + y).reshape(4, 6)))
        self.assertTrue(_candidates(graph.outputs[0], 1))
        self.assertFalse(_candidates(graph.outputs[0], 0))
        values = [input_tensor('v' + str(i), (3, 8)).reshape(4, 6) for i in range(5)]
        total = values[0]
        for node in values[1:]: total = total + node
        self.assertFalse(_candidates(total, 1))
        self.assertFalse(_candidates(values[0] + values[1].sum(1, keepdims=True), 1))
        from aks.assertions import after
        token = input_tensor('token', (), 'i32')
        self.assertFalse(_candidates(after(token, values[0]) + values[1], 1))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeLaneReadGroupTests(unittest.TestCase):
    def test_typed_views_and_masked_tails(self):
        import numpy as np
        from aks import DType
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler()
        backend = os.environ['AKS_BROADCAST_RESHAPE_BACKEND']
        for dtype in ('f16', 'bf16', 'f32', 'i8', 'u8', 'i32', 'bool'):
            for count in (2, 3, 4):
                nodes = [input_tensor('x' + str(i), (3, 8), dtype).reshape(4, 6)
                         for i in range(count)]
                value = nodes[0]
                for node in nodes[1:]:
                    value = value ^ node if dtype == 'bool' else value + node
                graph = Kernel('typed_group', value)
                exe = compiler.build(graph, backend=backend,
                                     schedule=Schedule(matrix_engine='sve', tile=(1, 16, 1)))
                for layout in ('C', 'F', 'negative'):
                    data = {}
                    guards = []
                    for i in range(count):
                        guard = guarded_empty((3, 8), DType(dtype).numpy_name)
                        raw = np.arange(24).reshape(3, 8) % 5
                        if dtype == 'bool': raw = (raw + i) % 2
                        guard.array[:] = raw
                        guards.append(guard)
                        array = guard.array
                        if layout == 'F': array = np.asfortranarray(array)
                        elif layout == 'negative': array = array[::-1, ::-1]
                        data['x' + str(i)] = array
                    output = guarded_empty(value.shape, value.dtype.numpy_name)
                    scratch = guarded_empty((exe.workspace_bytes,), 'u1')
                    call = exe.native(compiler).prepare(**data, outputs=(output.array,), workspace=scratch.array)
                    for _ in range(2):
                        np.testing.assert_array_equal(call()[0], graph.interpret(**data)[0])
                        for array in data.values(): array[:] = 0
                        output.check()
                        scratch.check()
                        for guard in guards: guard.check()


if __name__ == '__main__': unittest.main()
