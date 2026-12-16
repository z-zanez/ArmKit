"""Managed effect contracts; execution admission remains a separate gate."""

import copy
import ctypes
import unittest
from unittest.mock import Mock, patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.access import access_metadata, bound_accesses, input_accesses, validate_access_metadata
from aks.buffer_guard import prepare_native_entry
from aks.graph import plan_dependencies
from aks.ir import as_tensor
from aks.lowering import lower
from aks.program_bundle import _buffer_layout, _defined_reads, _layout_plan
from aks.runtime import Compiler, Executable
from aks.source_memory import buffer_input, memory_operation
from test_atomic_memory import CC, HAVE_LLVM, NATIVE, host_function
from test_source_memory import arguments, reference_alias, snapshots


def memory_kernel(operation='add', shape=(3,), name='buffer'):
    ref = buffer_input(name, shape, 'i32')
    values = () if operation == 'load' else (1,)
    return Kernel('memory_access_' + operation, memory_operation(as_tensor(0, 'i32'), ref, 0,
        *values, operation=operation, order='acquire' if operation == 'load' else
        'release' if operation == 'store' else 'acq_rel'))


def internal_executable(kernel, function=None):
    # Exercise managed binding independently of the intentionally closed loader.
    executable = Executable.__new__(Executable)
    executable._resolver = None
    executable.kernel = kernel
    executable.metadata = {'metadata': dict(abi=2, **access_metadata(kernel))}
    executable.workspace_bytes = lower(kernel).workspace_bytes
    executable._call = function or Mock(return_value=0)
    executable._handle = None
    return executable


class MemoryAccessTests(unittest.TestCase):
    def test_contract_derives_actual_operations_and_captures(self):
        for op, expected in [('load', (True, False)), ('store', (False, True)), ('add', (True, True))]:
            record, = input_accesses(memory_kernel(op))
            self.assertEqual((record.read, record.write), expected)
            self.assertTrue(record.reference)
        graph = reference_alias.trace(buffer_input('buffer', (3,), 'i32'), input_tensor('count', (), 'i32'))
        self.assertEqual({r.name: (r.read, r.write) for r in input_accesses(graph)},
                         {'buffer': (True, True), 'count': (True, False)})
        self.assertEqual(access_metadata(Kernel('pure', input_tensor('x', (3,)) + 1)), {})

    def test_metadata_cannot_erase_or_forge_effects(self):
        graph = memory_kernel()
        expected = access_metadata(graph)
        validate_access_metadata(graph, expected)
        corruptions = [{}, {'input_access': []}]
        for field, value in [('write', False), ('read', 1), ('reference', 1), ('name', 'other')]:
            record = copy.deepcopy(expected)
            record['input_access'][0][field] = value
            corruptions.append(record)
        for corrupted in corruptions:
            with self.assertRaisesRegex(ValueError, 'access contract'):
                validate_access_metadata(graph, corrupted)
        pure = Kernel('pure', input_tensor('x', (3,)) + 1)
        with self.assertRaisesRegex(ValueError, 'access contract'):
            validate_access_metadata(pure, expected)

    def test_compiler_source_emits_contract_on_both_exits(self):
        compiler = Compiler.__new__(Compiler)
        compiler.identity = {'scope': 'source-only'}
        graph = memory_kernel()
        for backend in ('llvm', 'c'):
            _, _, metadata = compiler._source(graph, backend, Schedule(), None)
            validate_access_metadata(graph, metadata)
            self.assertEqual(metadata['input_access'], access_metadata(graph)['input_access'])

    def test_python_binding_rejects_writes_and_aliases_before_execution(self):
        graph = snapshots.trace(*arguments())
        executable = internal_executable(graph)
        values = np.zeros(3, 'i4')
        values.flags.writeable = False
        with self.assertRaisesRegex(ValueError, 'writable'):
            executable.prepare(buffer=values, value=np.array(1, 'i4'))
        values.flags.writeable = True
        with self.assertRaisesRegex(ValueError, 'alias'):
            executable.prepare(buffer=values, value=values[:1].reshape(()))
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            executable.prepare(buffer=np.zeros(6, 'i4')[::2], value=np.array(1, 'i4'))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            executable.prepare(buffer=values, value=np.array(1, 'i4'),
                               outputs=tuple(values[i:i+1].reshape(()) for i in range(3)))
        executable._call.assert_not_called()

    def test_read_only_reference_and_prepared_metadata_guard(self):
        values = np.zeros(3, 'i4')
        values.flags.writeable = False
        read = internal_executable(memory_kernel('load')).prepare(buffer=values)
        self.assertIs(read.reads[0], values)
        self.assertEqual(len(read.writes), 1)
        read()
        values.flags.writeable = True
        call = internal_executable(memory_kernel()).prepare(buffer=values)
        self.assertIs(call.writes[0], values)
        values.flags.writeable = False
        with self.assertRaisesRegex(ValueError, 'metadata changed'): call()
        call.executable._call.assert_not_called()

    def test_write_and_read_hazards_are_inferred_without_explicit_edges(self):
        values = np.zeros(3, 'i4')
        store = internal_executable(memory_kernel('store')).prepare(buffer=values)
        reader = internal_executable(memory_kernel('load')).prepare(buffer=values)
        update = internal_executable(memory_kernel()).prepare(buffer=values)
        plan = plan_dependencies((store, reader, update))
        self.assertEqual(plan.stages, ((0,), (1,), (2,)))
        self.assertEqual({(e.source, e.target): e.reasons for e in plan.edges}, {
            (0, 1): ('read-after-write',),
            (0, 2): ('read-after-write', 'write-after-write'),
            (1, 2): ('write-after-read',)})
        with self.assertRaisesRegex(ValueError, 'cycle'):
            plan_dependencies((store, reader), dependencies=((1, 0),))
        other = internal_executable(memory_kernel()).prepare(buffer=np.zeros(3, 'i4'))
        self.assertEqual(plan_dependencies((store, other)).stages, ((0, 1),))

    def test_read_only_calls_can_overlap_but_updates_cannot(self):
        values = np.zeros(3, 'i4')
        reads = tuple(internal_executable(memory_kernel('load')).prepare(buffer=values) for _ in range(2))
        self.assertEqual(plan_dependencies(reads).stages, ((0, 1),))
        writes = tuple(internal_executable(memory_kernel()).prepare(buffer=values) for _ in range(2))
        self.assertEqual(plan_dependencies(writes).stages, ((0,), (1,)))
        with self.assertRaisesRegex(ValueError, 'arity'):
            bound_accesses(writes[0].executable.kernel, (), writes[0].outputs)

    def test_exported_layout_preserves_mutated_input_dependencies(self):
        values = np.zeros(3, 'i4')
        calls = tuple(internal_executable(memory_kernel(op)).prepare(buffer=values)
                      for op in ('store', 'load', 'add'))
        arrays = list({id(a): a for c in calls for a in (*c.inputs, *c.outputs, c.workspace)}.values())
        indices = {id(a): i for i, a in enumerate(arrays)}
        views, _ = _buffer_layout(arrays)
        data = dict(views=views, sequence=[0, 1, 2], dependencies=[],
                    calls=[dict(inputs=[indices[id(a)] for a in c.inputs],
                                outputs=[indices[id(a)] for a in c.outputs],
                                workspace=indices[id(c.workspace)], **access_metadata(c.executable.kernel))
                           for c in calls])
        self.assertEqual(_layout_plan(data), plan_dependencies(calls))
        # A scalar store does not establish initialization of the whole buffer.
        data['bindings'] = {}
        with self.assertRaisesRegex(ValueError, 'read-before-write'): _defined_reads(data)
        data['bindings'] = {'buffer': indices[id(values)]}
        _defined_reads(data)

    def test_native_entry_receives_derived_reference_flags(self):
        graph = snapshots.trace(*arguments())
        executable = internal_executable(graph)
        executable._call = ctypes.CFUNCTYPE(ctypes.c_int)(lambda: 0)
        module = Mock()
        with patch('aks.buffer_guard._require_runtime'), patch('aks.buffer_guard._load_module', return_value=module):
            prepare_native_entry(object(), executable)
        specs = {r[0]: r for r in module.make_entry.call_args.args[1]}
        self.assertEqual(specs['buffer'][3:], (True, True))
        self.assertEqual(len(specs['value']), 3)
        read = internal_executable(memory_kernel('load'))
        read._call = executable._call
        with patch('aks.buffer_guard._require_runtime'), patch('aks.buffer_guard._load_module', return_value=module):
            prepare_native_entry(object(), read)
        self.assertEqual(module.make_entry.call_args.args[1][0][3:], (True, False))


class ManagedMemoryExecutionChecks:
    backend = None

    def test_prepared_replay_mutates_inputs_and_returns_old_values(self):
        graph = snapshots.trace(*arguments())
        with host_function(lower(graph), self.backend) as function:
            executable = internal_executable(graph, function)
            values, increment = np.zeros(3, 'i4'), np.array(2, 'i4')
            call = executable.prepare(buffer=values, value=increment)
            self.assertEqual(tuple(int(x) for x in call()), (0, 2, 4))
            self.assertEqual(tuple(int(x) for x in call()), (4, 6, 8))
            self.assertEqual(values.tolist(), [8, 0, 0])
            values.flags.writeable = False
            with self.assertRaisesRegex(ValueError, 'metadata changed'): call()
            self.assertEqual(values[0], 8)

    def test_managed_alias_checks_prevent_native_mutation(self):
        graph = snapshots.trace(*arguments())
        with host_function(lower(graph), self.backend) as function:
            executable = internal_executable(graph, function)
            values = np.zeros(3, 'i4')
            with self.assertRaisesRegex(ValueError, 'alias'):
                executable(buffer=values, value=values[:1].reshape(()))
            np.testing.assert_array_equal(values, 0)


@unittest.skipUnless(CC or NATIVE, 'host C compiler required')
class ManagedMemoryCTests(ManagedMemoryExecutionChecks, unittest.TestCase):
    backend = 'c'


@unittest.skipUnless(HAVE_LLVM or NATIVE, 'host LLVM required')
class ManagedMemoryLLVMTests(ManagedMemoryExecutionChecks, unittest.TestCase):
    backend = 'llvm'


@unittest.skipUnless(NATIVE, 'scheduled Linux native buffer guard required')
class NativeMemoryAccessTests(unittest.TestCase):
    def test_fast_entry_rejects_readonly_aliases_and_strided_references(self):
        import tempfile
        graph = snapshots.trace(*arguments())
        with tempfile.TemporaryDirectory() as root, host_function(lower(graph), 'c') as function:
            compiler = Compiler(cache_dir=root)
            executable = internal_executable(graph, function)
            native = executable.native(compiler)
            values = np.zeros(3, 'i4')
            self.assertEqual(tuple(int(x) for x in native(buffer=values, value=np.array(1, 'i4'))), (0, 1, 2))
            values.flags.writeable = False
            with self.assertRaisesRegex(ValueError, 'writable'):
                native(buffer=values, value=np.array(1, 'i4'))
            values.flags.writeable = True
            with self.assertRaisesRegex(ValueError, 'alias'):
                native(buffer=values, value=values[:1].reshape(()))
            with self.assertRaisesRegex(ValueError, 'contiguous'):
                native(buffer=np.zeros(6, 'i4')[::2], value=np.array(1, 'i4'))
            self.assertEqual(values[0], 2)

    def test_fast_entry_accepts_readonly_load_and_checks_output_overlap(self):
        import tempfile
        graph = memory_kernel('load')
        with tempfile.TemporaryDirectory() as root, host_function(lower(graph), 'llvm') as function:
            native = internal_executable(graph, function).native(Compiler(cache_dir=root))
            values = np.array([7, 8, 9], 'i4')
            values.flags.writeable = False
            self.assertEqual(int(native(buffer=values)[0]), 7)
            values.flags.writeable = True
            with self.assertRaisesRegex(ValueError, 'overlap'):
                native(buffer=values, outputs=(values[:1].reshape(()),))
            np.testing.assert_array_equal(values, [7, 8, 9])


if __name__ == '__main__': unittest.main()
