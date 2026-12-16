"""Optional host execution and AArch64 compilation, not native Arm evidence."""

import ctypes
import importlib.util
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, kernel
from aks.arm import lower_sve
from aks.arm_codegen import VectorLLVMEmitter
from aks.codegen import LLVMEmitter
from aks.lowering import lower
from test_indexed_reductions import cases
from test_ordering import reference, assert_results


@kernel
def branch_order(x, flag):
    if flag:
        values, indices = x.sort(descending=True)
    else:
        values, indices = x.sort()
    return values, indices


def execute_host(llvm, graph, arrays, expected, schedule=None):
    program = lower(graph, schedule or Schedule(workspace_reuse=True))
    module = llvm.parse_assembly(LLVMEmitter().emit(program))
    module.verify()
    machine = llvm.Target.from_default_triple().create_target_machine()
    module.triple = llvm.get_default_triple()
    module.data_layout = str(machine.target_data)
    with llvm.create_mcjit_compiler(module, machine) as engine:
        engine.finalize_object()
        pointer = ctypes.POINTER(ctypes.c_void_p)
        call = ctypes.CFUNCTYPE(ctypes.c_int, pointer, pointer, ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)(engine.get_function_address('aks_kernel'))
        inputs = [arrays[node.attr('name')] for node in graph.inputs]
        outputs = [np.empty_like(e, order='C') for e in expected]
        inptrs = (ctypes.c_void_p * len(inputs))(*(a.ctypes.data for a in inputs))
        outptrs = (ctypes.c_void_p * len(outputs))(*(a.ctypes.data for a in outputs))
        steps = [s // a.itemsize for a in inputs for s in a.strides]
        strides = (ctypes.c_int64 * len(steps))(*steps)
        workspace = np.full(program.workspace_bytes + 128, 0xA5, 'u1')
        status = call(inptrs, outptrs, strides, workspace[64:].ctypes.data)
        if status: raise AssertionError('generated kernel failed')
        np.testing.assert_array_equal(workspace[:64], 0xA5)
        np.testing.assert_array_equal(workspace[-64:], 0xA5)
        return outputs


@unittest.skipUnless(importlib.util.find_spec('llvmlite'), 'optional LLVM verifier not installed')
class OrderingLLVMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from llvmlite import binding as llvm
        cls.llvm = llvm
        llvm.initialize_all_targets()
        llvm.initialize_all_asmprinters()

    def test_sve_objects_all_types_and_axes(self):
        machine = self.llvm.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for bits in (128, 384, 512):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            for dtype in ('f16', 'bf16', 'f32', 'i8', 'u8', 'i32'):
                x = input_tensor('x', (3, 17), dtype)
                for axis in (0, 1):
                    k = Kernel('order', x.topk(2, axis))
                    p = lower_sve(k, Schedule(matrix_engine='sve', tile=(1, bits // 32, 1), workspace_reuse=True), target)
                    module = self.llvm.parse_assembly(VectorLLVMEmitter().emit(p))
                    module.verify()
                    module.triple = 'aarch64-linux-gnu'
                    module.data_layout = str(machine.target_data)
                    self.assertTrue(machine.emit_object(module).startswith(b'\x7fELF'))

    def test_host_jit_stability_strides_padding_and_workspace_reuse(self):
        llvm = self.llvm
        for dtype in ('bf16', 'f32', 'f64', 'i8', 'u8', 'i32'):
            values = cases(dtype, (7, 19))
            x = input_tensor('x', values.shape, dtype)
            for axis, descending in ((0, False), (1, True)):
                k = Kernel('order', x.sort(axis, descending=descending))
                for reuse in (False, True):
                    p = lower(k, Schedule(workspace_reuse=reuse))
                    module = llvm.parse_assembly(LLVMEmitter().emit(p))
                    module.verify()
                    machine = llvm.Target.from_default_triple().create_target_machine()
                    module.triple = llvm.get_default_triple()
                    module.data_layout = str(machine.target_data)
                    with llvm.create_mcjit_compiler(module, machine) as engine:
                        engine.finalize_object()
                        pointer = ctypes.POINTER(ctypes.c_void_p)
                        call = ctypes.CFUNCTYPE(ctypes.c_int, pointer, pointer, ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)(engine.get_function_address('aks_kernel'))
                        for array in (values, values[::-1, ::-1], np.broadcast_to(values[3], values.shape)):
                            expected = reference(array, axis, descending=descending)
                            guards = [np.full(e.size + 32, 37, dtype=e.dtype) for e in expected]
                            outputs = tuple(g[16:-16].reshape(e.shape) for g, e in zip(guards, expected))
                            inputs = (ctypes.c_void_p * 1)(array.ctypes.data)
                            outptrs = (ctypes.c_void_p * len(outputs))(*(a.ctypes.data for a in outputs))
                            strides = (ctypes.c_int64 * array.ndim)(*(s // array.itemsize for s in array.strides))
                            workspace = np.full(p.workspace_bytes + 128, 0xA5, 'u1')
                            self.assertEqual(call(inputs, outptrs, strides, workspace[64:].ctypes.data), 0)
                            assert_results(self, outputs, expected)
                            for guard in guards:
                                np.testing.assert_array_equal(guard[:16], 37)
                                np.testing.assert_array_equal(guard[-16:], 37)
                            np.testing.assert_array_equal(workspace[:64], 0xA5)
                            np.testing.assert_array_equal(workspace[-64:], 0xA5)

    def test_host_jit_topk_sizes_higher_rank_and_nested_order(self):
        rng = np.random.default_rng(117)
        for n in (0, 1, 3, 15, 16, 17, 31, 33, 65):
            values = rng.integers(-3, 4, (2, 3, n)).astype('f4')
            if n: values[0, 0, -1] = np.nan
            x = input_tensor('x', values.shape)
            for axis in (0, 1, 2):
                count = min(3, values.shape[axis])
                for descending in (False, True):
                    graph = Kernel('top', x.topk(count, axis, largest=descending))
                    expected = reference(values, axis, count, descending)
                    assert_results(self, execute_host(self.llvm, graph, {'x': values}, expected), expected)
        values = cases('f32', (7, 19))
        x = input_tensor('x', values.shape)
        graph = Kernel('nested', x.topk(5)[1].sort())
        expected = reference(reference(values, 1, 5, True)[1], 1)
        assert_results(self, execute_host(self.llvm, graph, {'x': values}, expected), expected)

    def test_host_jit_runtime_branch_lifetime(self):
        values = cases('f32', (7, 19))
        x, flag = input_tensor('x', values.shape), input_tensor('flag', (), 'bool')
        graph = branch_order.trace(x, flag)
        for descending in (False, True):
            expected = reference(values, 1, descending=descending)
            actual = execute_host(self.llvm, graph, {'x': values, 'flag': np.array(descending)}, expected)
            assert_results(self, actual, expected)
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True), target)
        module = self.llvm.parse_assembly(VectorLLVMEmitter().emit(program))
        module.verify()


if __name__ == '__main__': unittest.main()
