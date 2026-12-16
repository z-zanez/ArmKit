"""Logical view bounds and injectivity govern vector reference memory."""
import ctypes
from dataclasses import replace
import os
import unittest

import numpy as np

from aks import Buffer, Schedule, arange, input_tensor, kernel, load, store
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.atomic_memory import ATOMIC_ALIGNMENT_STATUS, ATOMIC_BOUNDS_STATUS, ATOMIC_LAYOUT_STATUS, _walk
from aks.lowering import lower
from aks.reference_memory import validate_instruction
from aks.source_memory import buffer_input
from test_atomic_memory import CC, HAVE_LLVM, NATIVE, host_function
from test_auto_schedule import TARGET
from test_source_memory import SourceMemoryExecutionChecks, invoke_program


@kernel
def read_view(buffer, indices, mask):
    return load(buffer, indices, mask=mask)


@kernel
def update_view(buffer, origin, values, mask):
    indices = origin + arange(values.shape[-1])
    before = load(buffer, indices, mask=mask)
    store(buffer, indices, values, mask=mask)
    return before, load(buffer, indices, mask=mask)


@kernel
def write_view(buffer, origin, values, mask):
    return store(buffer, origin + arange(values.shape[-1]), values, mask=mask)


def view_for(root, kind):
    if kind == 'transpose': return root.T
    if kind == 'slice': return root[1:, ::-2].T.reshape(-1)
    if kind == 'reverse': return root.reshape(-1)[::-1]
    if kind == 'broadcast': return root[:1, :3].broadcast_to((4, 3))
    if kind == 'nested': return root[::-1, 1::2].T.reshape(root.shape[0], -1)[:, ::-1].reshape(-1)
    if kind == 'empty': return root[:0].T
    if kind == 'identity': return root.reshape(-1)
    raise ValueError(kind)


def graph(kind='slice', dtype='i32', source=update_view, shape=(37,)):
    view = view_for(buffer_input('buffer', (5, 23), dtype), kind)
    if source is read_view:
        return source.trace(view, input_tensor('indices', shape, 'i32'), input_tensor('mask', shape, 'bool'))
    return source.trace(view, input_tensor('origin', (), 'i32'), input_tensor('values', shape, dtype),
                        input_tensor('mask', shape, 'bool'))


def sve(value):
    return lower_sve(value, Schedule(matrix_engine='sve', tile=(1, 32, 1)), TARGET)


def public_update(buffer: Buffer, origin, values, mask):
    return update_view(buffer[1:, ::-2].T.reshape(-1), origin, values, mask)


class VectorViewContracts(unittest.TestCase):
    def test_both_emitters_for_all_types_and_vector_lengths(self):
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for dtype in ('f32', 'i32', 'i8', 'u8', 'bool'):
            for kind in ('transpose', 'slice', 'reverse', 'nested', 'broadcast'):
                for bits in (128, 256, 512):
                    program = lower_sve(graph(kind, dtype), Schedule(matrix_engine='sve', tile=(1, bits // 32, 1)),
                                        replace(TARGET, sve_bits=bits))
                    operations = list(_walk(program.body))
                    self.assertEqual(sum(i.op == 'reference_vector_read' for i in operations), 4)
                    writes = [i for i in operations if i.op == 'reference_vector_write']
                    self.assertEqual(len(writes), 0 if kind == 'broadcast' else 2)
                    self.assertTrue(all(write.attrs.get('unique') is True for write in writes))
                    c, llvm = VectorCEmitter().emit(program), VectorLLVMEmitter().emit(program)
                    if writes:
                        self.assertIn('scatter_s32', c)
                        self.assertIn('llvm.masked.scatter', llvm)
                    module = binding.parse_assembly(llvm)
                    module.verify()
                    self.assertTrue(machine.emit_object(module))

    def test_scatter_requires_explicit_unique_address_proof(self):
        write = next(i for i in _walk(sve(graph()).body) if i.op == 'reference_vector_write')
        for attrs in ({'input': 0, 'storage': 'i32'},
                      {'input': 0, 'storage': 'i32', 'unique': False},
                      {'input': 0, 'storage': 'i32', 'unique': 1},
                      {'input': 0, 'storage': 'i32', 'unique': True, 'contiguous': True}):
            with self.assertRaises((TypeError, ValueError)):
                validate_instruction(replace(write, attrs=attrs))
        with self.assertRaises(ValueError):
            validate_instruction(replace(write, op='reference_vector_read'))

    def test_empty_and_oversized_intermediate_views_remain_scalar(self):
        root = buffer_input('buffer', (1,), 'i32')
        large = root.broadcast_to((2147483648,))[:37]
        value = read_view.trace(large, arange(37), input_tensor('mask', (37,), 'bool'))
        for case in (value, graph('empty')):
            self.assertFalse(any(i.op.startswith('reference_vector_') for i in _walk(sve(case).body)))

    def test_identity_view_keeps_contiguous_path(self):
        writes = [i for i in _walk(sve(graph('identity')).body) if i.op == 'reference_vector_write']
        self.assertTrue(writes[0].attrs['contiguous'])


class ViewExecution:
    check = SourceMemoryExecutionChecks.check
    program = staticmethod(lower)

    def test_masked_view_abi_bounds_alignment_and_layout(self):
        program = self.program(graph('slice', source=read_view))
        data = dict(buffer=np.arange(115, dtype='i4').reshape(5, 23),
                    indices=np.zeros(37, 'i4'), mask=np.ones(37, bool))
        nodes = program.kernel.inputs
        pointers = (ctypes.c_void_p * len(nodes))(*(data[n.attr('name')].ctypes.data for n in nodes))
        output = np.empty(37, 'i4')
        outputs = (ctypes.c_void_p * 1)(output.ctypes.data)
        strides = (ctypes.c_int64 * program.stride_count)(*(stride // data[n.attr('name')].itemsize
            for n in nodes for stride in data[n.attr('name')].strides))
        scratch = np.empty((program.workspace_bytes + 7) // 8, 'f8')
        slot = next(i for i, n in enumerate(nodes) if n.attr('name') == 'buffer')
        stride_slot = sum(len(n.shape) for n in nodes[:slot])
        with host_function(program, self.backend) as function:
            def run(): return function(pointers, outputs, strides, scratch.ctypes.data)
            pointers[slot] = None
            data['mask'][...] = False
            self.assertEqual(run(), 0)
            data['mask'][...] = True
            data['indices'][18] = 48
            data['mask'][...] = False
            data['mask'][18] = True
            self.assertEqual(run(), ATOMIC_BOUNDS_STATUS)
            data['indices'][...] = 0
            data['mask'][...] = True
            self.assertEqual(run(), ATOMIC_ALIGNMENT_STATUS)
            pointers[slot] = data['buffer'].ctypes.data + 1
            self.assertEqual(run(), ATOMIC_ALIGNMENT_STATUS)
            pointers[slot] = data['buffer'].ctypes.data
            strides[stride_slot] += 1
            self.assertEqual(run(), ATOMIC_LAYOUT_STATUS)

    def test_scatter_preserves_fp32_bits_and_normalizes_bool(self):
        for dtype, values in (('f32', np.resize(np.array([0x80000000, 0, 0x7fc01234, 0x7f800000], 'u4'), 37).view('f4')),
                              ('bool', np.resize(np.array([0, 2, 255], 'u1'), 37).view(bool))):
            program = self.program(graph('reverse', dtype, source=write_view))
            data = dict(buffer=np.zeros((5, 23), values.dtype), origin=np.array(2, 'i4'),
                        values=values, mask=np.ones(37, bool))
            with host_function(program, self.backend) as function:
                function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                status, _ = invoke_program(function, program.kernel, data)
                self.assertEqual(status, 0)
            actual = data['buffer'].reshape(-1)[::-1][2:39]
            if dtype == 'bool': np.testing.assert_array_equal(actual.view('u1'), values.astype('u1'))
            else: np.testing.assert_array_equal(actual.view('u4'), values.view('u4'))

    def test_typed_views_masks_replay_and_ordered_snapshots(self):
        for kind in ('transpose', 'slice', 'reverse', 'nested', 'broadcast'):
            count = int(np.prod(view_for(buffer_input('buffer', (5, 23)), kind).shape))
            for dtype, numpy in (('f32', 'f4'), ('i32', 'i4'), ('i8', 'i1'), ('u8', 'u1'), ('bool', '?')):
                value = graph(kind, dtype, shape=(2, 37))
                for origin in (-3, 2, count - 2):
                    indices = np.arange(37) + origin
                    active = (indices >= 0) & (indices < count) & (np.arange(37) % 3 != 0)
                    self.check(value, dict(buffer=(np.arange(115) % 5).astype(numpy).reshape(5, 23),
                        origin=np.array(origin, 'i4'), values=(np.arange(74) % 7).astype(numpy).reshape(2, 37),
                        mask=np.broadcast_to(active, (2, 37)).copy()))

    def test_indirect_reads_observe_logical_view_domain(self):
        for kind in ('transpose', 'slice', 'reverse', 'nested', 'broadcast', 'empty'):
            value = graph(kind, source=read_view)
            count = int(np.prod(view_for(buffer_input('buffer', (5, 23)), kind).shape))
            indices = np.arange(37, dtype='i4') % max(count, 1)
            indices[::5] = -2147483648
            mask = (indices >= 0) & (indices < count)
            self.check(value, dict(buffer=np.arange(115, dtype='i4').reshape(5, 23),
                                   indices=indices, mask=mask))

    def test_view_bounds_fail_before_mapped_root_and_preserve_prefix(self):
        for kind in ('slice', 'transpose', 'reverse', 'nested'):
            count = int(np.prod(view_for(buffer_input('buffer', (5, 23)), kind).shape))
            value = graph(kind, source=write_view)
            program = self.program(value)
            data = dict(buffer=np.zeros((5, 23), 'i4'), origin=np.array(count-2, 'i4'),
                        values=np.arange(37, dtype='i4')+1, mask=np.ones(37, bool))
            expected = {name: array.copy() for name, array in data.items()}
            with self.assertRaisesRegex(RuntimeError, str(ATOMIC_BOUNDS_STATUS)): value.interpret(**expected)
            with host_function(program, self.backend) as function:
                function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                status, _ = invoke_program(function, program.kernel, data)
                self.assertEqual(status, ATOMIC_BOUNDS_STATUS)
                np.testing.assert_array_equal(data['buffer'], expected['buffer'])
                data['mask'][2:] = False
                status, _ = invoke_program(function, program.kernel, data)
                self.assertEqual(status, 0)
                data['mask'][...] = True
                data['origin'][...] = -1
                data['buffer'][...] = 0
                status, _ = invoke_program(function, program.kernel, data)
                self.assertEqual(status, ATOMIC_BOUNDS_STATUS)
                self.assertFalse(data['buffer'].any())


@unittest.skipUnless(CC, 'host C compiler required')
class ViewFixtureCTests(ViewExecution, unittest.TestCase):
    backend = 'c'


@unittest.skipUnless(HAVE_LLVM, 'host LLVM required')
class ViewFixtureLLVMTests(ViewExecution, unittest.TestCase):
    backend = 'llvm'


@unittest.skipUnless(NATIVE, 'scheduled SVE execution required')
class VectorViewCTests(ViewExecution, unittest.TestCase):
    backend = 'c'
    program = staticmethod(sve)


@unittest.skipUnless(NATIVE, 'scheduled SVE execution required')
class VectorViewLLVMTests(ViewExecution, unittest.TestCase):
    backend = 'llvm'
    program = staticmethod(sve)


@unittest.skipUnless(NATIVE, 'scheduled SVE execution required')
class NativeVectorViewWorkflow(unittest.TestCase):
    def test_prepared_replay_and_compiler_free_reload(self):
        from pathlib import Path
        from unittest.mock import patch
        from aks import jit, load_function
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'vector-view-workflow'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'cache')
        backend = os.environ['AKS_VECTOR_VIEW_BACKEND']
        data = dict(buffer=np.arange(115, dtype='i4').reshape(5, 23), origin=np.array(2, 'i4'),
                    values=np.arange(37, dtype='i4'), mask=np.arange(37) % 3 != 0)
        oracle = graph()
        def check(call):
            expected_data = {name: value.copy() for name, value in data.items()}
            expected = oracle.interpret(**expected_data)
            actual = call()
            for a, b in zip(actual, expected): np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(data['buffer'], expected_data['buffer'])
        with jit(public_update, compiler=compiler, backend=backend,
                 schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1))) as fn:
            with fn.prepare(**data) as call:
                check(call)
                data['values'] += 2
                check(call)
                bundle = call.export(root / 'bundle')
        with patch.object(Compiler, 'build', side_effect=AssertionError('reload compiled')):
            with load_function(bundle) as fn:
                with fn.prepare(**data) as call:
                    data['values'] -= 5
                    check(call)
