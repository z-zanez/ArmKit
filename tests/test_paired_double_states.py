import unittest
from ctypes import c_int, c_int64, c_void_p, CDLL
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import shutil

import numpy as np
from aks import Kernel, for_loop, input_tensor
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower


def recurrence(width, fused):
    x, y, a, b = (input_tensor(name, (width,), 'f64') for name in ('x', 'y', 'a', 'b'))
    steps = input_tensor('steps', (), 'i32')
    def update(i, x, y, a, b):
        shared = a + i.cast('f64')
        if fused:
            return shared.fma(b, x), shared.fma(b + 1.0, y)
        return shared * b + x, shared * (b + 1.0) + y
    return Kernel('recurrence', for_loop(steps, (x, y), update, captures=(a, b)))


class PairedDoubleStates(unittest.TestCase):
    def test_indirect_unroll_needs_index_dependency_and_fma(self):
        from aks.lowering import Instruction, Value
        from aks.paired_states import uses_indirect_fma
        offset, index = Value('offset', 'i64'), Value('index', 'i32')
        address, operand = Value('address', 'i64'), Value('operand', 'f64')
        lookup = Instruction('reference_read', index, (offset,))
        widen = Instruction('cast', address, (index,))
        load = Instruction('reference_read', operand, (address,))
        fma = Instruction('pair64_fma')
        self.assertTrue(uses_indirect_fma([lookup, widen, load, fma]))
        self.assertFalse(uses_indirect_fma([lookup, load, fma]))
        self.assertFalse(uses_indirect_fma([lookup, widen, load]))

    def test_codegen_and_fallback(self):
        for width, expected in ((4, True), (5, False), (64, False)):
            for fused in (False, True):
                text = LLVMEmitter().emit(lower(recurrence(width, fused)))
                self.assertEqual('@llvm.fma.v2f64' in text, expected and fused)
                self.assertEqual('fmul <2 x double>' in text, expected and not fused)

    @unittest.skipUnless(shutil.which('clang'), 'Clang required')
    def test_rounding_on_both_backends(self):
        for backend, emitter in [('c', CEmitter), ('ll', LLVMEmitter)]:
            for fused in (False, True):
                with self.subTest(backend=backend, fused=fused), TemporaryDirectory() as tmp:
                    graph = recurrence(4, fused)
                    p = lower(graph)
                    source = Path(tmp) / ('kernel.' + backend)
                    lib = Path(tmp) / 'kernel.so'
                    source.write_text(emitter().emit(p))
                    subprocess.run(['clang', '-O3', '-ffp-contract=off', '-shared', '-fPIC',
                                    str(source), '-o', str(lib)], check=True)
                    fn = CDLL(str(lib)).aks_kernel
                    fn.restype, fn.argtypes = c_int, [c_void_p] * 4
                    arrays = dict(a=np.full(4, 1+2.0**-27), b=np.full(4, 1-2.0**-27),
                                  x=np.full(4, -1.0), y=np.full(4, -2.0), steps=np.array(1, 'i4'))
                    inputs = [arrays[n.attr('name')] for n in graph.inputs]
                    strides = [stride // a.itemsize for a in inputs for stride in a.strides]
                    scratch = np.empty(max(1,p.workspace_bytes), 'u1')
                    outputs = [np.empty(4) for _ in graph.outputs]
                    for trips in (0, 1):
                        arrays['steps'][()] = trips
                        status = fn((c_void_p*len(inputs))(*(a.ctypes.data for a in inputs)),
                                    (c_void_p*2)(*(a.ctypes.data for a in outputs)),
                                    (c_int64*len(strides))(*strides),scratch.ctypes.data)
                        self.assertEqual(status, 0)
                        x = -1.0 if not trips else (-2.0**-54 if fused else 0.0)
                        y = -2.0 if not trips else (2.0**-27-2.0**-54 if fused else 2.0**-27)
                        for out, value in zip(outputs,(x,y)):
                            np.testing.assert_array_equal(out, np.full(4,value))
