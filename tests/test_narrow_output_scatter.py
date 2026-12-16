"""Narrow scattered stores preserve scalar-store conversions and inactive lanes."""
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from test_output_layout import destination


DTYPES = ('i8', 'u8', 'bool', 'f16', 'bf16')


class NarrowOutputScatterTests(unittest.TestCase):
    def test_all_vector_lengths_and_storage_conversions(self):
        from llvmlite import binding
        for bits in range(128, 2049, 128):
            for dtype in DTYPES:
                x = input_tensor('x', (3, 19), dtype)
                program = lower_sve(Kernel('narrow_scatter', x),
                    Schedule(matrix_engine='sve', tile=(1, bits//32, 1), output_layout='strided'),
                    Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits))
                c, llvm = VectorCEmitter().emit(program), VectorLLVMEmitter().emit(program)
                self.assertIn('svst1h_scatter_s32index_' if dtype in ('f16', 'bf16')
                              else 'svst1b_scatter_s32offset_', c)
                suffix = {'f16': 'f16', 'bf16': 'i16'}.get(dtype, 'i8')
                self.assertIn('llvm.masked.scatter.nxv4'+suffix, llvm)
                binding.parse_assembly(llvm).verify()

    def test_contiguous_sources_preserve_original_emission(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        for dtype in DTYPES:
            x = input_tensor('x', (3, 19), dtype)
            graph = Kernel('narrow_contiguous', x)
            schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
            candidate = lower_sve(graph, schedule, target)
            with patch('aks.output_layout._scatter_output_supported', return_value=False):
                baseline = lower_sve(graph, schedule, target)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(candidate), emitter().emit(baseline))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeNarrowOutputScatterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.compiler, cls.target = Compiler(), Target.host()

    def build_pair(self, graph, backend):
        schedule = Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits//32, 1), output_layout='strided')
        with patch('aks.output_layout._scatter_output_supported', return_value=False):
            baseline = self.compiler.build(graph, backend=backend, schedule=schedule)
        return baseline, self.compiler.build(graph, backend=backend, schedule=schedule)

    def check_pair(self, graph, values, modes=('padded', 'reverse', 'transpose', 'plain')):
        for backend in ('c', 'llvm'):
            pair = self.build_pair(graph, backend)
            for mode in modes:
                results = []
                for exe in pair:
                    destinations = [destination(node.shape, node.dtype.numpy_name, mode) for node in graph.outputs]
                    scratch = np.full(exe.workspace_bytes+128, 173, 'u1')
                    original = values.tobytes()
                    call = exe.prepare(x=values, outputs=tuple(d[1] for d in destinations), workspace=scratch[64:-64])
                    for _ in range(2): call()
                    results.append([out.tobytes() for _, out, _ in destinations])
                    for storage, _, touched in destinations:
                        np.testing.assert_array_equal(storage[~touched], np.array(93, dtype=storage.dtype))
                    np.testing.assert_array_equal(scratch[:64], 173)
                    np.testing.assert_array_equal(scratch[-64:], 173)
                    self.assertEqual(values.tobytes(), original)
                for node, before, after in zip(graph.outputs, *results):
                    a, b = np.frombuffer(before, 'u1'), np.frombuffer(after, 'u1')
                    mismatch = np.flatnonzero(a != b)
                    self.assertFalse(mismatch.size, (backend, node.dtype.value, mode, mismatch[:8].tolist()))
            yield pair[1]

    def test_storage_bits_and_views(self):
        for dtype in DTYPES:
            x = input_tensor('x', (256, 256) if dtype in ('f16', 'bf16') else (17, 31), dtype)
            words = np.arange(65536, dtype='u2') if dtype in ('f16', 'bf16') else np.arange(256, dtype='u1')
            values = np.resize(words.view(x.dtype.numpy_name), x.shape)
            list(self.check_pair(Kernel('narrow_bits', x), values))
            for shape in ((0, 19), (1, 1), (2, 3, 19)):
                x = input_tensor('x', shape, dtype)
                values = np.resize(words.view(x.dtype.numpy_name), shape)
                list(self.check_pair(Kernel('narrow_edges', x), values))

    def test_conversion_rounding_saturation_and_nonfinite(self):
        values = np.resize(np.array([-np.inf, -1e30, -65520., -128.5, -127.5, -2.5, -1.5,
            -.5, -0., 0., .5, 1.5, 2.5, 126.5, 127.5, 254.5, 255.5, 65504.,
            65520., 1e30, np.inf, np.nan, 1.00390625, 1.01171875, 2**-25], 'f4'), (3, 41))[:, ::-1]
        x = input_tensor('x', values.shape)
        outputs = tuple(x.cast(dtype, rounding=rounding, saturate=True)
                        for dtype in ('i8', 'u8') for rounding in ('nearest_even', 'trunc', 'floor', 'ceil'))
        outputs += (x.cast('bool'), x.cast('f16'), x.cast('bf16'))
        list(self.check_pair(Kernel('narrow_conversions', outputs), values))

    def test_wide_stride_fallback_and_signed_boundaries(self):
        lanes = self.target.sve_bits//32
        steps = (-(2**31//(lanes-1)), (2**31-1)//(lanes-1), -(1 << 35), 1 << 35)
        for backend in ('c', 'llvm'):
            for dtype in DTYPES:
                x = input_tensor('x', (2, 1), dtype)
                values = np.array([[1], [0]], dtype=x.dtype.numpy_name)
                _, exe = self.build_pair(Kernel('narrow_wide_stride', x), backend)
                size = values.itemsize
                for step in steps:
                    storage = np.full(34, 93, dtype=values.dtype)
                    output = np.ndarray((2, 1), dtype=values.dtype, buffer=storage,
                                        offset=16*size, strides=(size, step*size))
                    exe(x=values, outputs=(output,))
                    self.assertEqual(output.tobytes(), values.tobytes())
                    np.testing.assert_array_equal(storage[:16], np.array(93, dtype=storage.dtype))
                    np.testing.assert_array_equal(storage[18:], np.array(93, dtype=storage.dtype))

    def test_parallel_columns_and_machine_instructions(self):
        from aks.pool import NativePool
        with NativePool(2, compiler=self.compiler) as pool:
            for dtype in DTYPES:
                x = input_tensor('x', (19, 37), dtype)
                values = (np.arange(19*37).reshape(19, 37)%71).astype(x.dtype.numpy_name)
                graph = Kernel('narrow_columns', x)
                for backend in ('c', 'llvm'):
                    exe = self.compiler.build(graph, backend=backend, pool=pool,
                        schedule=Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits//32, 1),
                            threads=2, task_axis=1, task_rows=17, output_layout='strided'))
                    for mode in ('transpose', 'reverse', 'padded'):
                        storage, output, touched = destination(values.shape, values.dtype, mode)
                        exe(x=values, outputs=(output,))
                        self.assertEqual(output.tobytes(), values.tobytes())
                        np.testing.assert_array_equal(storage[~touched], np.array(93, dtype=storage.dtype))
                    _, serial = self.build_pair(graph, backend)
                    objdump = Path(self.compiler.identity['compiler']).with_name('llvm-objdump')
                    assembly = subprocess.run([str(objdump), '-d', str(serial.library)], check=True,
                                              capture_output=True, text=True).stdout
                    mnemonic = 'st1h' if dtype in ('f16', 'bf16') else 'st1b'
                    self.assertRegex(assembly, rf'\b{mnemonic}\b[^\n]*\[[^\n]*z\d+\.')
                    self.assertNotIn('smstart', assembly)


if __name__ == '__main__': unittest.main()
