"""Optional host JIT and AArch64 object checks, not LX2 native qualification."""

import ctypes
import importlib.util
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorLLVMEmitter
from aks.codegen import LLVMEmitter
from aks.lowering import lower
from test_indexed_reductions import cases


@unittest.skipUnless(importlib.util.find_spec('llvmlite'), 'optional LLVM verifier not installed')
class IndexedLLVMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from llvmlite import binding as llvm
        cls.llvm = llvm
        llvm.initialize_all_targets()
        llvm.initialize_all_asmprinters()

    def test_aarch64_verifier_and_object_emission(self):
        llvm = self.llvm
        machine = llvm.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(2, 32, 1), workspace_reuse=True)
        for dtype in ('f16', 'bf16', 'f32', 'i8', 'u8', 'i32'):
            for shape in ((1,), (3, 67), (2, 3, 17)):
                x = input_tensor('x', shape, dtype)
                k = Kernel('indices', tuple(getattr(x, op)(axis, keep) for op in ('argmax', 'argmin')
                                            for axis in range(len(shape)) for keep in (False, True)))
                program = lower_sve(k, schedule, target)
                module = llvm.parse_assembly(VectorLLVMEmitter().emit(program))
                module.verify()
                module.triple = 'aarch64-linux-gnu'
                module.data_layout = str(machine.target_data)
                self.assertTrue(machine.emit_object(module).startswith(b'\x7fELF'))

    def test_scalar_jit_special_values_negative_strides_and_guards(self):
        llvm = self.llvm
        for dtype in ('bf16', 'f32', 'f64', 'i8', 'u8', 'i32'):
            x = input_tensor('x', (7, 67), dtype)
            k = Kernel('indices', (x.argmax(), x.argmin(0, True), x.T.argmax(0).argmin(), x[:, ::-1].argmin()))
            program = lower(k)
            module = llvm.parse_assembly(LLVMEmitter().emit(program))
            module.verify()
            machine = llvm.Target.from_default_triple().create_target_machine()
            module.triple = llvm.get_default_triple()
            module.data_layout = str(machine.target_data)
            with llvm.create_mcjit_compiler(module, machine) as engine:
                engine.finalize_object()
                ptrs = ctypes.POINTER(ctypes.c_void_p)
                call = ctypes.CFUNCTYPE(ctypes.c_int, ptrs, ptrs, ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)(
                    engine.get_function_address('aks_kernel'))
                values = cases(dtype)
                for array in (values, values[::-1, ::-1], np.broadcast_to(values[3], values.shape)):
                    expected = k.interpret(x=array)
                    guards = [np.full(e.size + 32, -123456, 'i4') for e in expected]
                    outputs = tuple(g[16:-16].reshape(e.shape) for g, e in zip(guards, expected))
                    inputs = (ctypes.c_void_p * 1)(array.ctypes.data)
                    pointers = (ctypes.c_void_p * len(outputs))(*(o.ctypes.data for o in outputs))
                    strides = (ctypes.c_int64 * array.ndim)(*(s // array.itemsize for s in array.strides))
                    workspace = np.full(program.workspace_bytes + 128, 0xA5, 'u1')
                    self.assertEqual(call(inputs, pointers, strides, workspace[64:].ctypes.data), 0)
                    for actual, wanted, guard in zip(outputs, expected, guards):
                        np.testing.assert_array_equal(actual, wanted)
                        np.testing.assert_array_equal(guard[:16], -123456)
                        np.testing.assert_array_equal(guard[-16:], -123456)
                    np.testing.assert_array_equal(workspace[:64], 0xA5)
                    np.testing.assert_array_equal(workspace[-64:], 0xA5)


if __name__ == '__main__': unittest.main()
