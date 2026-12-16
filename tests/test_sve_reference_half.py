"""Half reference vectorization preserves payload bits and conversion boundaries."""
from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Buffer, Schedule, arange, input_tensor, kernel, load, select, store
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.atomic_memory import ATOMIC_BOUNDS_STATUS, _walk
from aks.lowering import Value
from aks.reference_memory import validate_instruction
from aks.source_memory import buffer_input
from test_atomic_memory import NATIVE, host_function
from test_auto_schedule import TARGET
from test_source_memory import invoke_program
from test_sve_reference_strides import strided_write


@kernel
def half_read(buffer, indices, mask, fallback):
    result = load(buffer, indices, mask=mask, other=fallback)
    return result, result.cast('f32')


@kernel
def half_linear_read(buffer, origin, mask, fallback):
    result = load(buffer, origin + arange(mask.shape[-1]), mask=mask, other=fallback)
    return result, result.cast('f32')


@kernel
def half_computed(buffer, values, other, mask):
    index = arange(values.shape[-1])
    before = load(buffer, index, mask=mask, other=values + other)
    store(buffer, index, values + other, mask=mask)
    store(buffer, index * 2, select(mask, values, other), mask=mask)
    return before, load(buffer, index, mask=mask)


@kernel
def half_reshaped(buffer, values, mask):
    copied = values.reshape(2, 37).T.reshape(-1)
    return store(buffer, arange(74), copied, mask=mask)


def program(value, old=False, bits=512):
    schedule = Schedule(matrix_engine='sve', tile=(1, bits // 32, 1))
    target = replace(TARGET, sve_bits=bits)
    if old:
        with patch('aks.sve_reference.lower_read', return_value=None), patch('aks.sve_reference.lower_write', return_value=None):
            return lower_sve(value, schedule, target)
    return lower_sve(value, schedule, target)


def copy_graph(dtype='f16', width=37, stride=1, view='root'):
    root = buffer_input('buffer', (3, width + 7), dtype)
    return strided_write.trace(root.T if view == 'transpose' else root,
        input_tensor('origin', (), 'i32'), input_tensor('values', (width,), dtype),
        input_tensor('mask', (width,), 'bool'), stride)


def public_copy(buffer: Buffer, origin, values, mask):
    return strided_write(buffer.T, origin, values, mask, 2)


class HalfReferenceContracts(unittest.TestCase):
    def test_input_padding_uses_vector_load_through_effect_wrappers(self):
        for dtype in ('f16', 'bf16'):
            value = half_linear_read.trace(buffer_input('buffer', (65536,), dtype),
                input_tensor('origin', (), 'i32'), input_tensor('mask', (37,), 'bool'),
                input_tensor('fallback', (37,), dtype))
            lowered = program(value)
            instructions = tuple(_walk(lowered.body))
            self.assertTrue(any(i.op == 'arm_gather' and i.attrs.get('storage') == dtype
                                for i in instructions))
            self.assertFalse(any(i.op == 'arm_lane_predicate' for i in instructions))

    def test_both_formats_emit_raw_stores_at_all_vector_lengths(self):
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for dtype in ('f16', 'bf16'):
            for bits in (128, 256, 512):
                for stride, view in ((1, 'root'), (-2, 'root'), (2, 'transpose')):
                    lowered = program(copy_graph(dtype, stride=stride, view=view), bits=bits)
                    write = next(i for i in _walk(lowered.body) if i.op == 'reference_vector_write')
                    self.assertEqual(write.args[2].dtype, 'vi32')
                    validate_instruction(write)
                    with self.assertRaises(TypeError):
                        validate_instruction(replace(write, args=(*write.args[:2], Value('bad', 'vf32'), *write.args[3:])))
                    self.assertIn('svst1h', VectorCEmitter().emit(lowered))
                    llvm = VectorLLVMEmitter().emit(lowered)
                    self.assertIn('i16', llvm)
                    module = binding.parse_assembly(llvm)
                    module.verify()
                    self.assertTrue(machine.emit_object(module))

    def test_gathers_fallbacks_computed_stores_and_raw_reshape_compile(self):
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for dtype in ('f16', 'bf16'):
            root = buffer_input('buffer', (191,), dtype)
            cases = (half_read.trace(root, input_tensor('indices', (74,), 'i32'),
                input_tensor('mask', (74,), 'bool'), input_tensor('fallback', (74,), dtype)),
                half_computed.trace(root, input_tensor('values', (74,), dtype),
                    input_tensor('other', (74,), dtype), input_tensor('mask', (74,), 'bool')),
                half_reshaped.trace(root, input_tensor('values', (74,), dtype), input_tensor('mask', (74,), 'bool')))
            for value in cases:
                lowered = program(value)
                VectorCEmitter().emit(lowered)
                module = binding.parse_assembly(VectorLLVMEmitter().emit(lowered))
                module.verify()
                self.assertTrue(machine.emit_object(module))


class NativeHalfExecution:
    def compare(self, value, data):
        outcomes = []
        for old in (True, False):
            copied = {name: array.copy(order='K') for name, array in data.items()}
            # Keep immutable source strides as part of the input contract.
            for name in copied:
                if name != 'buffer': copied[name] = data[name]
            lowered = program(value, old=old)
            with host_function(lowered, self.backend) as function:
                function.workspace_owner = np.empty((lowered.workspace_bytes + 7) // 8, 'f8')
                status, outputs = invoke_program(function, lowered.kernel, copied)
            outcomes.append((status, outputs, copied['buffer']))
        self.assertEqual(outcomes[0][0], outcomes[1][0])
        for before, after in zip(outcomes[0][1], outcomes[1][1]):
            np.testing.assert_array_equal(before.reshape(-1).view('u1'), after.reshape(-1).view('u1'))
        np.testing.assert_array_equal(outcomes[0][2].view('u1'), outcomes[1][2].view('u1'))
        return outcomes[1]

    def test_all_65536_payloads_are_preserved_by_raw_stores(self):
        import ml_dtypes
        for dtype, numpy in (('f16', np.float16), ('bf16', ml_dtypes.bfloat16)):
            bits = np.arange(65536, dtype='u2')
            for stride, view, layout in ((1, 'root', 'reverse'), (2, 'transpose', 'stride')):
                values = bits[::-1].view(numpy) if layout == 'reverse' else np.repeat(bits, 2)[::2].view(numpy)
                data = dict(buffer=np.zeros((3, 65543), numpy), origin=np.array(3, 'i4'),
                            values=values, mask=np.ones(65536, bool))
                status, _, actual = self.compare(copy_graph(dtype, 65536, stride, view), data)
                self.assertEqual(status, 0)
                index = 3 + np.arange(65536) * stride
                got = actual.view('u2').T.flat[index] if view == 'transpose' else actual.view('u2').flat[index]
                np.testing.assert_array_equal(got, values.view('u2'))

    def test_all_payload_reads_match_prior_scalar_conversion(self):
        import ml_dtypes
        for dtype, numpy in (('f16', np.float16), ('bf16', ml_dtypes.bfloat16)):
            root = buffer_input('buffer', (65536,), dtype)
            value = half_read.trace(root, input_tensor('indices', (65536,), 'i32'),
                input_tensor('mask', (65536,), 'bool'), input_tensor('fallback', (65536,), dtype))
            bits = np.arange(65536, dtype='u2')
            for mask in (np.ones(65536, bool), np.arange(65536) % 3 != 0):
                self.assertEqual(self.compare(value, dict(buffer=bits.view(numpy).copy(),
                    indices=np.arange(65535, -1, -1, dtype='i4'), mask=mask, fallback=bits.view(numpy)))[0], 0)

    def test_contiguous_payloads_and_masked_negative_origin(self):
        import ml_dtypes
        for dtype, numpy in (('f16', np.float16), ('bf16', ml_dtypes.bfloat16)):
            value = half_linear_read.trace(buffer_input('buffer', (65536,), dtype),
                input_tensor('origin', (), 'i32'), input_tensor('mask', (65536,), 'bool'),
                input_tensor('fallback', (65536,), dtype))
            bits = np.arange(65536, dtype='u2')
            for origin in (0, -3):
                mask = np.arange(65536) % 3 != 0
                if origin < 0:
                    mask[:3] = False
                self.assertEqual(self.compare(value, dict(buffer=bits.view(numpy).copy(),
                    origin=np.array(origin, 'i4'), mask=mask, fallback=bits[::-1].view(numpy)))[0], 0)

    def test_computed_half_values_masks_and_reshape(self):
        import ml_dtypes
        for dtype, numpy in (('f16', np.float16), ('bf16', ml_dtypes.bfloat16)):
            bits = np.resize(np.array([0, 1, 0x8000, 0x3c01, 0x7c00, 0x7c01, 0x7fc1, 0xffff], 'u2'), 74)
            root = buffer_input('buffer', (191,), dtype)
            data = dict(buffer=np.zeros(191, numpy), values=bits.view(numpy),
                        other=np.full(74, .25, numpy), mask=np.arange(74) % 3 != 0)
            value = half_computed.trace(root, input_tensor('values', (74,), dtype),
                input_tensor('other', (74,), dtype), input_tensor('mask', (74,), 'bool'))
            self.assertEqual(self.compare(value, data)[0], 0)
            value = half_reshaped.trace(root, input_tensor('values', (74,), dtype), input_tensor('mask', (74,), 'bool'))
            del data['other']
            self.assertEqual(self.compare(value, data)[0], 0)

    def test_half_prefix_failure_preserves_raw_values(self):
        import ml_dtypes
        for dtype, numpy in (('f16', np.float16), ('bf16', ml_dtypes.bfloat16)):
            bits = np.resize(np.array([0x7c01, 0x7f81, 0xffff], 'u2'), 37)
            value = copy_graph(dtype, stride=2)
            data = dict(buffer=np.zeros((3, 44), numpy), origin=np.array(127, 'i4'),
                        values=bits.view(numpy), mask=np.ones(37, bool))
            self.assertEqual(self.compare(value, data)[0], ATOMIC_BOUNDS_STATUS)
            data['mask'][3:] = False
            self.assertEqual(self.compare(value, data)[0], 0)


@unittest.skipUnless(NATIVE, 'scheduled half-format SVE execution required')
class HalfReferenceCTests(NativeHalfExecution, unittest.TestCase):
    backend = 'c'


@unittest.skipUnless(NATIVE, 'scheduled half-format SVE execution required')
class HalfReferenceLLVMTests(NativeHalfExecution, unittest.TestCase):
    backend = 'llvm'


@unittest.skipUnless(NATIVE, 'scheduled half-format SVE execution required')
class NativeHalfWorkflow(unittest.TestCase):
    def test_default_jit_raw_copy_replay_and_reload(self):
        from pathlib import Path
        import ml_dtypes
        from aks import jit, load_function
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'half-workflow'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'cache')
        for dtype, numpy in (('f16', np.float16), ('bf16', ml_dtypes.bfloat16)):
            data = dict(buffer=np.zeros((3, 44), numpy), origin=np.array(2, 'i4'),
                values=np.resize(np.array([1, 0x8000, 0x7c01, 0x7f81, 0xffff], 'u2'), 37).view(numpy),
                mask=np.arange(37) % 3 != 0)
            def check(call):
                call()
                selected = 2 + np.arange(37)[data['mask']] * 2
                np.testing.assert_array_equal(data['buffer'].view('u2').T.flat[selected],
                                              data['values'].view('u2')[data['mask']])
            with jit(public_copy, compiler=compiler, backend=os.environ['AKS_HALF_REFERENCE_BACKEND']) as fn:
                check(lambda: fn(**data))
                with fn.prepare(**data) as call:
                    data['values'].view('u2')[:] ^= 0x8000
                    check(call)
                    bundle = call.export(root / dtype)
            with patch.object(Compiler, 'build', side_effect=AssertionError('reload compiled')):
                with load_function(bundle) as fn:
                    with fn.prepare(**data) as call:
                        check(call)
