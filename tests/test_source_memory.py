"""Internal source references and ordered atomics through structured regions."""

import ctypes
import json
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor, kernel, for_loop, cond
from aks.atomic_memory import ATOMIC_BOUNDS_STATUS, BufferRef, validate_program
from aks.codegen import CEmitter, LLVMEmitter
from aks.frontend import FrontendError
from aks.lowering import lower
from aks.source_memory import (accesses, atomic_load, atomic_store, atomic_add, atomic_exchange,
                        atomic_cas, buffer_input, memory_operation, memory_token)
from aks.transforms import common_subexpressions
from test_atomic_memory import CC, HAVE_LLVM, NATIVE, host_function


@kernel
def increment(buffer, value):
    return atomic_add(buffer, 0, value)


@kernel
def snapshots(buffer, value):
    first = atomic_load(buffer, 0)
    increment(buffer, value)
    second = atomic_load(buffer, 0)
    increment(buffer, value)
    return first, second, atomic_load(buffer, 0)


@kernel
def reference_alias(buffer, count):
    alias = buffer
    for i in range(count):
        if i % 2 == 0:
            atomic_add(alias, i % 3, 1)
        else:
            increment(buffer, 2)
    return atomic_load(alias, 0), atomic_load(buffer, 1), atomic_load(buffer, 2)


@kernel
def condition_updates(buffer, count):
    while atomic_add(buffer, 0, 1) < count:
        atomic_add(buffer, 1, 2)
    return atomic_load(buffer, 0), atomic_load(buffer, 1)


@kernel
def nested_exits(buffer, count):
    for i in range(count):
        if i == 1:
            continue
        for j in range(3):
            if j == 2:
                break
            atomic_add(buffer, i % 3, 1)
        if i == 4:
            break
    return atomic_load(buffer, 0), atomic_load(buffer, 1), atomic_load(buffer, 2)


@kernel
def empty_result(buffer, empty):
    atomic_add(buffer, 0, 1)
    return empty


@kernel
def masked_invalid(buffer, active):
    if active:
        return atomic_add(buffer, 7, 1)
    return 11


@kernel
def checked_update(buffer, accepted):
    atomic_add(buffer, 0, 1)
    assert accepted, 'update rejected'
    atomic_add(buffer, 0, 2)
    return atomic_load(buffer, 0)


@kernel
def exchange_and_cas(buffer, expected, desired):
    before = atomic_cas(buffer, 0, expected, desired)
    after = atomic_exchange(buffer, 0, expected)
    atomic_store(buffer, 1, desired)
    return before, after, atomic_load(buffer, 1)


@kernel
def scale_by_counter(buffer, values):
    scale = atomic_add(buffer, 0, 1.0)
    return values * scale


def arguments(dtype='i32'):
    return buffer_input('buffer', (3,), dtype), input_tensor('value', (), dtype)


def effectful_regions(kind):
    from aks.ir import as_tensor
    from aks.assertions import after
    from aks import while_loop
    ref, token = buffer_input('buffer', (1,), 'i32'), as_tensor(0, 'i32')
    predicate, bound = as_tensor(True, 'bool'), as_tensor(2, 'i32')
    def update(buffer):
        return memory_operation(token, buffer, 0, 1, operation='add', order='acq_rel')
    def iteration(index, state, buffer):
        return after(memory_token(update(buffer)), state + 1)
    def invoke():
        if kind == 'conditional': return cond(predicate, update, update, captures=(ref,))
        if kind == 'loop': return for_loop(bound, token, iteration, captures=(ref,))
        return while_loop(lambda state, buffer: state < 2, token,
                          lambda state, buffer: iteration(None, state, buffer), captures=(ref,))
    return Kernel('separate_regions', (invoke(), invoke()))


def invoke_program(function, graph, inputs):
    arrays = [inputs[node.attr('name')] for node in graph.inputs]
    outputs = tuple(np.full(node.shape, 99 if node.dtype.value == 'u8' else -99, node.dtype.numpy_name)
                    for node in graph.outputs)
    values = [stride // array.itemsize for array in arrays for stride in array.strides]
    status = function((ctypes.c_void_p * len(arrays))(*(array.ctypes.data for array in arrays)),
        (ctypes.c_void_p * len(outputs))(*(array.ctypes.data for array in outputs)),
        (ctypes.c_int64 * len(values))(*values),
        None if function.workspace_owner.size == 0 else function.workspace_owner.ctypes.data)
    return status, outputs


class SourceMemoryTests(unittest.TestCase):
    @unittest.skipUnless(HAVE_LLVM, 'optional LLVM verifier missing')
    def test_sve_scalar_effects_compose_with_vector_outputs(self):
        from llvmlite import binding as llvm
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        from test_auto_schedule import TARGET
        llvm.initialize_all_targets()
        llvm.initialize_all_asmprinters()
        machine = llvm.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve,+lse')
        cases = [scale_by_counter.trace(buffer_input('buffer', (1,), 'f32'), input_tensor('values', (35,))),
                 snapshots.trace(*arguments('f32')),
                 reference_alias.trace(buffer_input('buffer', (3,), 'i32'), input_tensor('count', (), 'i32')),
                 empty_result.trace(buffer_input('buffer', (1,), 'i32'), input_tensor('empty', (0,), 'i32'))]
        for graph in cases:
            program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, 32, 1)), TARGET)
            source = VectorLLVMEmitter().emit(program)
            module = llvm.parse_assembly(source)
            module.verify()
            module.triple = 'aarch64-linux-gnu'
            self.assertTrue(machine.emit_assembly(module))
            self.assertIn('__atomic_', VectorCEmitter().emit(program))

    def test_reference_snapshots_and_serialization(self):
        graph = snapshots.trace(*arguments())
        for variant in (graph, Kernel.from_json(graph.to_json()), common_subexpressions(graph)):
            data = np.array([3, 0, 0], 'i4')
            result = variant.interpret(buffer=data, value=np.array(2, 'i4'))
            self.assertEqual(tuple(int(x) for x in result), (3, 5, 7))
            self.assertEqual(data.tolist(), [7, 0, 0])
            self.assertEqual(accesses(variant), {'buffer': (True, True)})

    def test_references_are_not_tensor_values_or_loop_state(self):
        ref = buffer_input('buffer', (3,))
        with self.assertRaises(TypeError): Kernel('invalid', ref + 1)
        with self.assertRaises(TypeError): Kernel('invalid', ref)
        with self.assertRaises(TypeError): for_loop(3, ref, lambda i, state: state)
        with self.assertRaises(TypeError):
            memory_operation(buffer_input('token', (), 'i32'), ref, 0,
                             operation='load', order='acquire')
        with self.assertRaisesRegex(FrontendError, 'explicit buffer reference'):
            snapshots.trace(input_tensor('buffer', (3,), 'i32'), input_tensor('x', (), 'i32'))

    def test_specialization_and_capture_identity(self):
        graph = reference_alias.trace(buffer_input('buffer', ('N',), 'i32'), input_tensor('count', (), 'i32'))
        graph = Kernel.from_json(graph.to_json()).specialize({'N': 3})
        data = np.zeros(3, 'i4')
        self.assertEqual(tuple(int(x) for x in graph.interpret(buffer=data, count=np.array(5, 'i4'))), (5, 1, 1))
        program = lower(graph)
        slot = next(i for i, n in enumerate(program.kernel.inputs) if n.attr('name') == 'buffer')
        self.assertEqual(set(validate_program(program)), {BufferRef('input', slot)})
        self.assertEqual(accesses(graph), {'buffer': (True, True)})

    def test_empty_effects_masks_and_bounds(self):
        graph = empty_result.trace(buffer_input('buffer', (1,), 'i32'), input_tensor('empty', (0,), 'i32'))
        shared = np.zeros(1, 'i4')
        self.assertEqual(graph.interpret(buffer=shared, empty=np.empty(0, 'i4'))[0].size, 0)
        self.assertEqual(shared[0], 1)
        self.assertTrue(lower(graph).body)
        graph = masked_invalid.trace(buffer_input('buffer', (0,), 'i32'), input_tensor('active', (), 'bool'))
        self.assertEqual(graph.interpret(buffer=np.empty(0, 'i4'), active=np.array(False))[0], 11)
        with self.assertRaisesRegex(RuntimeError, str(ATOMIC_BOUNDS_STATUS)):
            graph.interpret(buffer=np.empty(0, 'i4'), active=np.array(True))

    def test_while_test_side_effects_and_loop_exits(self):
        for source, expected in ((condition_updates, [5, 8, 0]), (nested_exits, [4, 0, 2])):
            graph = source.trace(buffer_input('buffer', (3,), 'i32'), input_tensor('count', (), 'i32'))
            data = np.zeros(3, 'i4')
            graph.interpret(buffer=data, count=np.array(4, 'i4'))
            self.assertEqual(data.tolist(), expected)

    def test_reference_binding_checks(self):
        graph = snapshots.trace(*arguments())
        data = np.zeros(3, 'i4')
        data.flags.writeable = False
        with self.assertRaisesRegex(ValueError, 'writable'):
            graph.interpret(buffer=data, value=np.array(1, 'i4'))
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            graph.interpret(buffer=np.zeros(6, 'i4')[::2], value=np.array(1, 'i4'))
        data = np.zeros(3, 'i4')
        with self.assertRaisesRegex(ValueError, 'alias'):
            graph.interpret(buffer=data, value=data[:1].reshape(()))

    def test_reference_kind_cannot_be_erased_in_region_encoding(self):
        from aks.control_flow import regions
        graph = reference_alias.trace(buffer_input('buffer', (3,), 'i32'), input_tensor('count', (), 'i32'))
        record = graph.to_dict(include_sources=False)
        for node in record['nodes']:
            if node['op'] != 'loop_result': continue
            region = json.loads(node['attrs']['body'])
            for parameter in region['nodes']:
                if parameter['op'] == 'buffer_input':
                    parameter['op'] = 'input'
                    break
            node['attrs']['body'] = json.dumps(region)
            break
        with self.assertRaises((TypeError, ValueError)):
            Kernel.from_json(json.dumps(record))

    def test_read_only_reference_and_exact_effect_summary(self):
        from aks.ir import as_tensor
        ref = buffer_input('buffer', (2,), 'f32')
        read = memory_operation(as_tensor(0, 'i32'), ref, 0, operation='load', order='acquire')
        graph = Kernel('reader', read)
        shared = np.array([3, 4], 'f4')
        shared.flags.writeable = False
        self.assertEqual(graph.interpret(buffer=shared)[0], 3)
        self.assertEqual(accesses(graph), {'buffer': (True, False)})

    def test_cse_never_merges_separate_memory_effects(self):
        from aks.ir import as_tensor
        ref = buffer_input('buffer', (1,), 'i32')
        token = as_tensor(0, 'i32')
        left = memory_operation(token, ref, 0, 1, operation='add', order='acq_rel')
        right = memory_operation(token, ref, 0, 1, operation='add', order='acq_rel')
        graph = common_subexpressions(Kernel('distinct', (left, right)))
        self.assertEqual(sum(n.op == 'memory_add' for n in graph.nodes), 2)
        shared = np.zeros(1, 'i4')
        self.assertEqual(tuple(int(n) for n in graph.interpret(buffer=shared)), (0, 1))

    def test_effectful_region_invocations_remain_distinct(self):
        for kind in ('conditional', 'loop', 'while'):
            graph = effectful_regions(kind)
            self.assertEqual(graph.digest, effectful_regions(kind).digest)
            for version in (graph, Kernel.from_json(graph.to_json()), common_subexpressions(graph)):
                shared = np.zeros(1, 'i4')
                actual = tuple(int(n) for n in version.interpret(buffer=shared))
                self.assertEqual(actual, (0, 1) if kind == 'conditional' else (2, 2))
                self.assertEqual(shared[0], 2 if kind == 'conditional' else 4)

    def test_runtime_admission_requires_effect_contract_and_explicit_sharing(self):
        from unittest.mock import patch
        from aks.runtime import Compiler, Executable
        graph = snapshots.trace(*arguments())
        compiler = Compiler.__new__(Compiler)
        compiler.identity = {'scope': 'source-only-test'}
        source, _, metadata = compiler._source(graph, 'llvm', Schedule(), None)
        self.assertIn('atomicrmw', source)
        self.assertTrue(metadata['input_access'])
        with patch('aks.runtime.platform.system', return_value='Linux'):
            with self.assertRaisesRegex(NotImplementedError, 'parallel sharing'):
                Compiler.__new__(Compiler).build(graph, schedule=Schedule(threads=4))
        with self.assertRaisesRegex(ValueError, 'access contract'):
            Executable(graph, 'must-not-load', {'metadata': {}})


class SourceMemoryExecutionChecks:
    dtypes = (('i32', 'i4'), ('f32', 'f4'), ('f64', 'f8'))

    def program(self, graph):
        return lower(graph)

    def test_distinct_effectful_regions(self):
        for kind in ('conditional', 'loop', 'while'):
            self.check(effectful_regions(kind), {'buffer': np.zeros(1, 'i4')})

    def check(self, graph, inputs):
        expected_inputs = {name: array.copy() for name, array in inputs.items()}
        expected = graph.interpret(**expected_inputs)
        program = self.program(graph)
        with host_function(program, self.backend) as function:
            function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
            status, actual = invoke_program(function, program.kernel, inputs)
        self.assertEqual(status, 0)
        for left, right in zip(actual, expected): np.testing.assert_array_equal(left, right)
        for name in inputs: np.testing.assert_array_equal(inputs[name], expected_inputs[name])

    def test_helpers_preserve_snapshot_values(self):
        for dtype, kind in self.dtypes:
            self.check(snapshots.trace(*arguments(dtype)),
                {'buffer': np.array([3, 0, 0], kind), 'value': np.array(2, kind)})

    def test_nested_references_and_loop_exits(self):
        for source in (reference_alias, nested_exits, condition_updates):
            for count in (0, 4, 8):
                self.check(source.trace(buffer_input('buffer', (3,), 'i32'), input_tensor('count', (), 'i32')),
                           {'buffer': np.zeros(3, 'i4'), 'count': np.array(count, 'i4')})

    def test_empty_output_and_masked_empty_input(self):
        self.check(empty_result.trace(buffer_input('buffer', (1,), 'i32'), input_tensor('empty', (0,), 'i32')),
                   {'buffer': np.zeros(1, 'i4'), 'empty': np.empty(0, 'i4')})
        self.check(masked_invalid.trace(buffer_input('buffer', (0,), 'i32'), input_tensor('active', (), 'bool')),
                   {'buffer': np.empty(0, 'i4'), 'active': np.array(False)})

    def test_cas_exchange_store(self):
        for dtype, kind in self.dtypes:
            for expected in (3, 4):
                graph = exchange_and_cas.trace(buffer_input('buffer', (2,), dtype),
                            input_tensor('expected', (), dtype), input_tensor('desired', (), dtype))
                self.check(graph, {'buffer': np.array([3, 0], kind), 'expected': np.array(expected, kind),
                                   'desired': np.array(7, kind)})

    def test_failure_retains_earlier_effects_and_recovers(self):
        graph = checked_update.trace(buffer_input('buffer', (1,), 'i32'), input_tensor('accepted', (), 'bool'))
        program = self.program(graph)
        shared = np.zeros(1, 'i4')
        with host_function(program, self.backend) as function:
            function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
            inputs = dict(buffer=shared, accepted=np.array(False))
            status, _ = invoke_program(function, program.kernel, inputs)
            self.assertGreaterEqual(status, 0x40000000)
            self.assertEqual(shared[0], 1)
            inputs['accepted'][...] = True
            status, outputs = invoke_program(function, program.kernel, inputs)
            self.assertEqual(status, 0)
            self.assertEqual(shared[0], 4)
            self.assertEqual(outputs[0], 4)


@unittest.skipUnless(HAVE_LLVM or NATIVE, 'host LLVM runtime or allocated compiler missing')
class SourceMemoryLLVMTests(SourceMemoryExecutionChecks, unittest.TestCase):
    backend = 'llvm'


@unittest.skipUnless(CC or NATIVE, 'host C compiler or allocated compiler missing')
class SourceMemoryCTests(SourceMemoryExecutionChecks, unittest.TestCase):
    backend = 'c'


class SourceMemorySVEChecks(SourceMemoryExecutionChecks):
    dtypes = (('i32', 'i4'), ('f32', 'f4'))

    def program(self, graph):
        from aks import Target
        from aks.arm import lower_sve
        return lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, 32, 1)), Target.host())

    def test_vector_consumer(self):
        self.check(scale_by_counter.trace(buffer_input('buffer', (1,), 'f32'), input_tensor('values', (35,))),
                   {'buffer': np.array([3], 'f4'), 'values': np.arange(35, dtype='f4')})


@unittest.skipUnless(NATIVE, 'scheduled Arm compiler required')
class SourceMemorySVELLVMTests(SourceMemorySVEChecks, unittest.TestCase):
    backend = 'llvm'


@unittest.skipUnless(NATIVE, 'scheduled Arm compiler required')
class SourceMemorySVECTests(SourceMemorySVEChecks, unittest.TestCase):
    backend = 'c'


if __name__ == '__main__': unittest.main()
