"""Direct immutable operands preserve checked reference memory semantics."""
from dataclasses import replace
from contextlib import nullcontext
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Buffer, Kernel, Schedule, arange, input_tensor, kernel, load, store
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.atomic_memory import ATOMIC_BOUNDS_STATUS, _walk
from aks.source_memory import buffer_input
from test_atomic_memory import NATIVE, host_function
from test_auto_schedule import TARGET
from test_source_memory import invoke_program


DTYPES = ('f32', 'i32', 'i8', 'u8', 'bool', 'f16', 'bf16')


@kernel
def read_operands(buffer, indices, mask, values):
    return load(buffer.T, indices, mask=mask, other=values)


@kernel
def write_operands(buffer, origin, mask, values):
    return store(buffer.T, origin + arange(values.shape[-1]) * 2, values, mask=mask)


@kernel
def ordered_operands(buffer, origin, mask, values):
    indices = origin + arange(values.shape[-1]) * 2
    before = load(buffer.T, indices, mask=mask, other=values)
    store(buffer.T, indices, values, mask=mask)
    return before, load(buffer.T, indices, mask=mask, other=before)


def public_operands(buffer: Buffer, origin, mask, values):
    return ordered_operands(buffer, origin, mask, values)


def graph(dtype='f32', width=37, operation='read'):
    shape = (3, width)
    root = buffer_input('buffer', (5, width + 17), dtype)
    mask, values = input_tensor('mask', shape, 'bool'), input_tensor('values', shape, dtype)
    if operation == 'read':
        return read_operands.trace(root, input_tensor('indices', shape, 'i32'), mask, values)
    source = write_operands if operation == 'write' else ordered_operands
    return source.trace(root, input_tensor('origin', (), 'i32'), mask, values)


def program(value, *, old=False, bits=512):
    schedule = Schedule(matrix_engine='sve', tile=(1, bits // 32, 1))
    with patch('aks.sve_reference._operand_views', return_value=frozenset()) if old else nullcontext():
        return lower_sve(value, schedule, replace(TARGET, sve_bits=bits))


def layout(array, kind):
    if kind == 'reverse':
        return array[:, ::-1]
    if kind == 'strided':
        return np.repeat(array, 3, axis=-1)[:, ::3]
    if kind == 'column':
        return np.asfortranarray(array)
    if kind == 'broadcast':
        return np.broadcast_to(array[:1, :1], array.shape)
    return array.copy()


def arrays(value, kind='dense', sparse=True, *, payloads=False):
    result = {}
    for node in value.inputs:
        name = node.attr('name')
        count = int(np.prod(node.shape))
        if name == 'origin':
            result[name] = np.array(3, 'i4')
            continue
        values = np.arange(count).reshape(node.shape)
        if name == 'indices':
            values = ((values * 17) % (5 * (node.shape[-1] + 17))).astype('i4')
        elif name == 'mask':
            values = np.where(values % 3 == 0, 0 if sparse else 3, 255).astype('u1').view('?')
        else:
            values = (values % 13).astype(node.dtype.numpy_name)
            if payloads and name == 'values':
                if node.dtype.value in ('f16', 'bf16'):
                    values = np.resize(np.array([0, 1, 0x8000, 0x7c01, 0x7f81, 0xffff], 'u2'), node.shape).view(node.dtype.numpy_name)
                elif node.dtype.value == 'f32':
                    values = np.resize(np.array([0, 1, 0x80000000, 0x7f800001, 0x7fc00001, 0xffffffff], 'u4'), node.shape).view('f4')
                elif node.dtype.value == 'bool':
                    values = np.resize(np.array([0, 1, 2, 255], 'u1'), node.shape).view('?')
        result[name] = values if name == 'buffer' else layout(values, kind)
    return result


class OperandContracts(unittest.TestCase):
    def test_operand_loops_use_bounded_descriptor_versions(self):
        for operation in ('read', 'write', 'ordered'):
            value = graph(operation=operation)
            lowered = program(value)
            gathers = [ins for ins in _walk(lowered.body) if ins.op == 'arm_gather']
            self.assertTrue(any(ins.attrs.get('unit_stride') for ins in gathers))
            self.assertTrue(any(not ins.attrs.get('unit_stride') for ins in gathers))
            versions = 0
            def check_versions(block):
                nonlocal versions
                for index, ins in enumerate(block):
                    if ins.op == 'if' and len(ins.body) == 1 and ins.body[0].op == 'for':
                        if any(i.op == 'arm_gather' and i.attrs.get('unit_stride') for i in _walk(ins.body)):
                            opposite, fallback = block[index + 1:index + 3]
                            self.assertEqual(opposite.op, 'logical_not')
                            self.assertEqual(opposite.args, ins.args)
                            self.assertEqual(fallback.op, 'if')
                            self.assertEqual(fallback.args, (opposite.result,))
                            effect = lambda body: [i.op for i in _walk(body) if i.op.startswith('reference_') or i.op == 'check']
                            self.assertEqual(effect(ins.body), effect(fallback.body))
                            versions += 1
                    check_versions(ins.body)
            check_versions(lowered.body)
            self.assertGreater(versions, 0)
            with patch('aks.sve_reference._version_operands', side_effect=lambda lowerer, body: body):
                previous = program(value)
            self.assertEqual(lowered.workspace_bytes, previous.workspace_bytes)
            # One guarded copy per memory loop, not a Cartesian product of layouts.
            self.assertLessEqual(len(list(_walk(lowered.body))), 3 * len(list(_walk(previous.body))))

    def test_typed_operand_codegen_and_workspace(self):
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for dtype in DTYPES:
            for operation in ('read', 'write', 'ordered'):
                value = graph(dtype, operation=operation)
                for bits in (128, 256, 512):
                    before, after = program(value, old=True, bits=bits), program(value, bits=bits)
                    self.assertLess(after.workspace_bytes, before.workspace_bytes)
                    self.assertEqual(after.setup, [])
                    if operation == 'write':
                        self.assertEqual(after.workspace_bytes, 0)
                    VectorCEmitter().emit(after)
                    module = binding.parse_assembly(VectorLLVMEmitter().emit(after))
                    module.verify()
                    self.assertTrue(machine.emit_object(module))

    def test_scope_restores_even_after_failure_and_skips_saved_values(self):
        from aks.sve_reference import _operand_views, vector_operand
        x = input_tensor('x', (3, 37))
        saved = frozenset((input_tensor('other', (37,)),))
        lowerer = SimpleNamespace(materialized={}, region_values={}, direct_read_views=saved)
        transposed = x.T
        self.assertEqual(_operand_views(lowerer, transposed), frozenset((x, transposed)))
        lowerer.materialized[x] = (0, 'f32')
        self.assertEqual(_operand_views(lowerer, x), frozenset())
        lowerer.vector_expression = lambda *args: (_ for _ in ()).throw(RuntimeError('sentinel'))
        with self.assertRaisesRegex(RuntimeError, 'sentinel'):
            vector_operand(lowerer, x, (), -1, None, [])
        self.assertIs(lowerer.direct_read_views, saved)

    def test_unrelated_expressions_and_scalar_reference_paths_are_unchanged(self):
        from test_sve_reference import graph as reference_graph
        x = input_tensor('x', (37,))
        for value in (Kernel('plain', x + 1), reference_graph(shape=()), graph(width=0)):
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(program(value, old=True)), emitter().emit(program(value)))


class NativeOperandExecution:
    def compare(self, value, data):
        outcomes = []
        for old in (True, False):
            bound = dict(data, buffer=data['buffer'].copy())
            lowered = program(value, old=old)
            with host_function(lowered, self.backend) as function:
                function.workspace_owner = np.empty((lowered.workspace_bytes + 7) // 8, 'f8')
                status, outputs = invoke_program(function, lowered.kernel, bound)
            outcomes.append((status, outputs, bound['buffer']))
        self.assertEqual(outcomes[0][0], outcomes[1][0])
        # Failed reads do not publish an output snapshot.
        for a, b in zip(outcomes[0][1], outcomes[1][1]) if outcomes[1][0] == 0 else ():
            np.testing.assert_array_equal(a.reshape(-1).view('u1'), b.reshape(-1).view('u1'))
        np.testing.assert_array_equal(outcomes[0][2].view('u1'), outcomes[1][2].view('u1'))
        return outcomes[1]

    def test_typed_strides_broadcasts_payloads_and_order(self):
        for dtype in DTYPES:
            for operation in ('read', 'write', 'ordered'):
                value = graph(dtype, operation=operation)
                for kind in ('dense', 'strided', 'reverse', 'column', 'broadcast'):
                    self.assertEqual(self.compare(value, arrays(value, kind, payloads=True))[0], 0)

    def test_invalid_prefix_recovery_and_inactive_input_lanes(self):
        for dtype in DTYPES:
            value = graph(dtype, operation='write')
            data = arrays(value, 'strided', sparse=False, payloads=True)
            data['origin'][...] = data['buffer'].size - 5
            self.assertEqual(self.compare(value, data)[0], ATOMIC_BOUNDS_STATUS)
            data['mask'][:, 3:] = False
            self.assertEqual(self.compare(value, data)[0], 0)

    def test_mixed_operand_layouts_and_masked_invalid_reads(self):
        for dtype in DTYPES:
            for operation in ('read', 'write', 'ordered'):
                value = graph(dtype, operation=operation)
                for changed in ('mask', 'values', 'indices'):
                    data = arrays(value, payloads=True)
                    if changed not in data:
                        continue
                    data[changed] = layout(data[changed], 'reverse')
                    self.assertEqual(self.compare(value, data)[0], 0)
            value = graph(dtype)
            data = arrays(value, 'strided', payloads=True)
            data['indices'][~data['mask']] = -1
            self.assertEqual(self.compare(value, data)[0], 0)
            data['mask'][...] = True
            self.assertEqual(self.compare(value, data)[0], ATOMIC_BOUNDS_STATUS)


@unittest.skipUnless(NATIVE, 'scheduled direct-reference-operand execution required')
class OperandCTests(NativeOperandExecution, unittest.TestCase):
    backend = 'c'


@unittest.skipUnless(NATIVE, 'scheduled direct-reference-operand execution required')
class OperandLLVMTests(NativeOperandExecution, unittest.TestCase):
    backend = 'llvm'


@unittest.skipUnless(NATIVE, 'scheduled direct-reference-operand execution required')
class NativeOperandWorkflow(unittest.TestCase):
    def test_default_jit_strided_replay_and_compiler_free_reload(self):
        from aks import jit, load_function
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'operand-workflow'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'cache')
        for dtype in ('f32', 'i32', 'bool', 'f16', 'bf16'):
            value = graph(dtype, operation='ordered')
            data = arrays(value, 'strided')
            def check(call):
                wanted = data['buffer'].copy()
                expected = value.interpret(**dict(data, buffer=wanted))
                for actual, reference in zip(call(), expected):
                    np.testing.assert_array_equal(actual, reference)
                np.testing.assert_array_equal(data['buffer'], wanted)
            with jit(public_operands, compiler=compiler, backend=os.environ['AKS_OPERAND_BACKEND']) as fn:
                check(lambda: fn(**data))
                with fn.prepare(**data) as call:
                    data['values'][...] = 2
                    check(call)
                    bundle = call.export(root / dtype)
            with patch.object(Compiler, 'build', side_effect=AssertionError('reload compiled')):
                with load_function(bundle) as fn:
                    with fn.prepare(**data) as call:
                        check(call)
