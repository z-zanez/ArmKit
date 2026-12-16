"""Affine scatter proofs include wrap, view mappings and ordered failures."""
from dataclasses import replace
import os
import unittest

import numpy as np

from aks import Buffer, Schedule, arange, input_tensor, kernel, load, store
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.atomic_memory import ATOMIC_BOUNDS_STATUS, _walk
from aks.lowering import lower
from aks.source_memory import buffer_input
from test_atomic_memory import CC, HAVE_LLVM, NATIVE, host_function
from test_auto_schedule import TARGET
from test_source_memory import SourceMemoryExecutionChecks, invoke_program


@kernel
def strided_write(buffer, origin, values, mask, stride):
    return store(buffer, origin + arange(values.shape[-1]) * stride, values, mask=mask)


@kernel
def strided_update(buffer, origin, values, mask, stride):
    indices = origin + arange(values.shape[-1]) * stride
    before = load(buffer, indices, mask=mask)
    store(buffer, indices, values, mask=mask)
    return before, load(buffer, indices, mask=mask)


def graph(stride=2, dtype='i32', shape=(37,), view='root', source=strided_update):
    root = buffer_input('buffer', (5, 47), dtype)
    reference = root.T if view == 'transpose' else root
    return source.trace(reference, input_tensor('origin', (), 'i32'),
        input_tensor('values', shape, dtype), input_tensor('mask', shape, 'bool'), stride)


def sve(value):
    return lower_sve(value, Schedule(matrix_engine='sve', tile=(1, 32, 1)), TARGET)


def public_update(buffer: Buffer, origin, values, mask, stride):
    return strided_update(buffer.T, origin, values, mask, stride)


class StridedStoreContracts(unittest.TestCase):
    def test_typed_scatter_at_each_vector_length(self):
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for dtype in ('f32', 'i32', 'i8', 'u8', 'bool'):
            for bits in (128, 256, 512):
                for stride in (-3, 2, 5):
                    value = graph(stride, dtype, source=strided_write)
                    program = lower_sve(value, Schedule(matrix_engine='sve', tile=(1, bits // 32, 1)),
                                        replace(TARGET, sve_bits=bits))
                    writes = [i for i in _walk(program.body) if i.op == 'reference_vector_write']
                    self.assertEqual(len(writes), 2)
                    self.assertTrue(all(write.attrs['unique'] for write in writes))
                    self.assertTrue(all('contiguous' not in write.attrs for write in writes))
                    self.assertIn('scatter_s32', VectorCEmitter().emit(program))
                    llvm = VectorLLVMEmitter().emit(program)
                    self.assertIn('llvm.masked.scatter', llvm)
                    module = binding.parse_assembly(llvm)
                    module.verify()
                    self.assertTrue(machine.emit_object(module))

    def test_wrapping_aliases_stay_ordered_but_short_chunks_can_scatter(self):
        for stride in (0, 1073741824, -2147483648):
            self.assertFalse(any(i.op == 'reference_vector_write'
                                 for i in _walk(sve(graph(stride, source=strided_write)).body)))
        short = sve(graph(1073741824, shape=(3,), source=strided_write))
        self.assertTrue(any(i.op == 'reference_vector_write' for i in _walk(short.body)))
        root = buffer_input('buffer', (1,), 'i32').broadcast_to((235,))
        value = strided_write.trace(root, input_tensor('origin', (), 'i32'),
            input_tensor('values', (37,), 'i32'), input_tensor('mask', (37,), 'bool'), 2)
        self.assertFalse(any(i.op == 'reference_vector_write' for i in _walk(sve(value).body)))

    def test_prior_unit_step_generated_sources_are_unchanged(self):
        from unittest.mock import patch
        from aks.access_analysis import IndexIncrementAnalysis
        def previous(self, node, axis, lanes, *, group_size=None):
            return self.increment(node, axis) == 1
        for view in ('root', 'transpose'):
            value = graph(1, view=view)
            with patch.object(IndexIncrementAnalysis, 'unique_lanes', previous):
                old = sve(value)
            new = sve(value)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(old), emitter().emit(new))


class StridedExecution:
    check = SourceMemoryExecutionChecks.check
    program = staticmethod(lower)

    def test_typed_strides_masks_and_overlapping_rows(self):
        for dtype, numpy in (('f32', 'f4'), ('i32', 'i4'), ('i8', 'i1'), ('u8', 'u1'), ('bool', '?')):
            for stride, origin, view in ((2, -3, 'root'), (-3, 105, 'root'), (5, 97, 'transpose')):
                indices = origin + np.arange(37) * stride
                active = (indices >= 0) & (indices < 235) & (np.arange(37) % 3 != 0)
                self.check(graph(stride, dtype, shape=(2, 37), view=view),
                    dict(buffer=(np.arange(235) % 7).astype(numpy).reshape(5, 47),
                        origin=np.array(origin, 'i4'), values=(np.arange(74) % 3).astype(numpy).reshape(2, 37),
                        mask=np.broadcast_to(active, (2, 37)).copy()))

    def test_modular_wrap_and_repeated_addresses_preserve_last_writer(self):
        for stride, origin, width in ((1073741824, 0, 37), (-2147483648, 0, 37),
                                     (2147483647, 2, 37), (0, 3, 37), (1073741824, 0, 3)):
            indices = (origin + np.arange(width, dtype='i8') * stride + 2**31) % 2**32 - 2**31
            active = (indices >= 0) & (indices < 235)
            with np.errstate(over='ignore'):
                self.check(graph(stride, shape=(2, width)),
                    dict(buffer=np.zeros((5, 47), 'i4'), origin=np.array(origin, 'i4'),
                        values=np.arange(2 * width, dtype='i4').reshape(2, width),
                        mask=np.broadcast_to(active, (2, width)).copy()))

    def test_invalid_chunk_writes_prefix_and_can_recover(self):
        for stride, origin, view in ((2, 229, 'root'), (-3, 7, 'root'), (5, 220, 'transpose')):
            value = graph(stride, view=view, source=strided_write)
            program = self.program(value)
            data = dict(buffer=np.zeros((5, 47), 'i4'), origin=np.array(origin, 'i4'),
                        values=np.arange(37, dtype='i4') + 1, mask=np.ones(37, bool))
            expected = {name: array.copy() for name, array in data.items()}
            with self.assertRaisesRegex(RuntimeError, str(ATOMIC_BOUNDS_STATUS)):
                value.interpret(**expected)
            with host_function(program, self.backend) as function:
                function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                status, _ = invoke_program(function, program.kernel, data)
                self.assertEqual(status, ATOMIC_BOUNDS_STATUS)
                np.testing.assert_array_equal(data['buffer'], expected['buffer'])
                index = origin + np.arange(37) * stride
                data['mask'][...] = (index >= 0) & (index < 235)
                self.assertEqual(invoke_program(function, program.kernel, data)[0], 0)


@unittest.skipUnless(CC, 'host C compiler required')
class StridedFixtureCTests(StridedExecution, unittest.TestCase):
    backend = 'c'


@unittest.skipUnless(HAVE_LLVM, 'host LLVM required')
class StridedFixtureLLVMTests(StridedExecution, unittest.TestCase):
    backend = 'llvm'


@unittest.skipUnless(NATIVE, 'scheduled SVE execution required')
class StridedStoreCTests(StridedExecution, unittest.TestCase):
    backend = 'c'
    program = staticmethod(sve)


@unittest.skipUnless(NATIVE, 'scheduled SVE execution required')
class StridedStoreLLVMTests(StridedExecution, unittest.TestCase):
    backend = 'llvm'
    program = staticmethod(sve)


@unittest.skipUnless(NATIVE, 'scheduled SVE execution required')
class NativeStridedWorkflow(unittest.TestCase):
    def test_default_jit_preparation_replay_and_reload(self):
        from pathlib import Path
        from unittest.mock import patch
        from aks import jit, load_function
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'strided-workflow'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'cache')
        data = dict(buffer=np.arange(235, dtype='i4').reshape(5, 47), origin=np.array(97, 'i4'),
                    values=np.arange(37, dtype='i4'), mask=np.arange(37) % 3 != 0)
        oracle = graph(-2, view='transpose')
        def check(call):
            expected_data = {name: array.copy() for name, array in data.items()}
            expected = oracle.interpret(**expected_data)
            for actual, wanted in zip(call(), expected): np.testing.assert_array_equal(actual, wanted)
            np.testing.assert_array_equal(data['buffer'], expected_data['buffer'])
        with jit(public_update, compiler=compiler, backend=os.environ['AKS_STRIDED_STORE_BACKEND']) as fn:
            check(lambda: fn(**data, stride=-2))
            with fn.prepare(**data, stride=-2) as call:
                data['values'] += 2
                check(call)
                bundle = call.export(root / 'bundle')
        with patch.object(Compiler, 'build', side_effect=AssertionError('reload compiled')):
            with load_function(bundle) as fn:
                with fn.prepare(**data, stride=-2) as call:
                    data['values'] -= 5
                    check(call)
