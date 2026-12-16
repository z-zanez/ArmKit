"""Shared-IR atomics: contracts, two exits, host contention and Arm codegen.

Host execution is correctness evidence for these exits, not LX2 validation.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.atomic_memory import (ATOMIC_ALIGNMENT_STATUS, ATOMIC_BOUNDS_STATUS,
                               FAILURE_ORDERS, ORDERS, atomic_instruction, validate_program)
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import Instruction, LoopProgram, Value


CC = os.environ.get('AKS_ATOMIC_TEST_CC') or shutil.which('gcc')
HAVE_LLVM = importlib.util.find_spec('llvmlite') is not None
NATIVE = os.environ.get('AKS_NATIVE_TESTS') == '1'
FUNCTION = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                           ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)


def make_program(operation='add', dtype='i32', *, order='acq_rel', failure=None,
                 extent=1, index=0, repeats=1, masked=False):
    values = input_tensor('values', (2,), dtype)
    kernel = Kernel('atomic_test', (values.sum().broadcast_to((extent,)),
                                    values.sum().broadcast_to((repeats,))))
    offset, zero, one = Value('offset', 'i64'), Value('zero', 'i64'), Value('one', 'i64')
    first, second, old, step = (Value('first', dtype), Value('second', dtype),
                                Value('old', dtype), Value('step', 'i64'))
    body = [Instruction('constant', offset, attrs={'value': index}),
            Instruction('constant', zero, attrs={'value': 0}),
            Instruction('constant', one, attrs={'value': 1}),
            Instruction('load', first, (zero,), {'input': 0}),
            Instruction('load', second, (one,), {'input': 0})]
    operands = () if operation == 'load' else ((first, second) if operation == 'cas' else (first,))
    atomic = atomic_instruction(operation, offset, *operands,
        result=None if operation == 'store' else old, order=order, failure_order=failure)
    nested = [atomic]
    if operation != 'store': nested.append(Instruction('store', args=(step, old), attrs={'output': 1}))
    if masked:
        predicate = Value('mask', 'bool')
        body.append(Instruction('constant', predicate, attrs={'value': False}))
        nested = [Instruction('if', args=(predicate,), body=nested)]
    body.append(Instruction('for', attrs={'iv': step, 'extent': repeats}, body=nested))
    return LoopProgram(kernel, Schedule(), body, 1)


@contextmanager
def host_function(program, backend):
    if NATIVE:
        from aks.runtime import Compiler
        vector = program.schedule.matrix_engine == 'sve'
        if vector:
            from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
            emitter = VectorLLVMEmitter() if backend == 'llvm' else VectorCEmitter()
        else:
            emitter = LLVMEmitter() if backend == 'llvm' else CEmitter()
        source = emitter.emit(program)
        retained = os.environ.get('AKS_TEST_ARTIFACTS')
        compiler = Compiler(cache_dir=Path(retained) / 'atomic-backend' if retained else None)
        metadata = dict(scope='atomic-loop-ir-tests', backend=backend, compiler=compiler.identity,
                        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                        flags=['-O2', '-shared', '-fPIC', '-fno-fast-math'] +
                              (['-march=armv8-a+sve'] if vector else []))
        library, _ = compiler._build_artifact(source, backend, metadata)
        loaded = ctypes.CDLL(str(library))
        function = loaded.aks_kernel
        function.restype, function.argtypes = ctypes.c_int, FUNCTION._argtypes_
        yield function
    elif backend == 'llvm':
        from llvmlite import binding as llvm
        llvm.initialize_native_target()
        llvm.initialize_native_asmprinter()
        module = llvm.parse_assembly(LLVMEmitter().emit(program))
        module.verify()
        module.triple = llvm.get_default_triple()
        # Execute on this host, including native half conversions where present;
        # a generic x86 target can introduce unavailable compiler-rt helpers.
        machine = llvm.Target.from_default_triple().create_target_machine(
            cpu=llvm.get_host_cpu_name(), features=llvm.get_host_cpu_features().flatten())
        with llvm.create_mcjit_compiler(module, machine) as engine:
            engine.finalize_object()
            yield FUNCTION(engine.get_function_address('aks_kernel'))
    else:
        with tempfile.TemporaryDirectory(prefix='aks-atomic-') as directory:
            source = Path(directory) / 'kernel.c'
            library = Path(directory) / ('kernel.dll' if os.name == 'nt' else 'kernel.so')
            source.write_text(CEmitter().emit(program), encoding='utf-8')
            subprocess.run([CC, '-std=c11', '-O2', '-shared', *([] if os.name == 'nt' else ['-fPIC']),
                            str(source), '-o', str(library), '-lm'], check=True, capture_output=True, text=True, timeout=60)
            loaded = ctypes.CDLL(str(library))
            function = loaded.aks_kernel
            function.restype, function.argtypes = ctypes.c_int, FUNCTION._argtypes_
            try:
                yield function
            finally:
                # End the context's native-code lifetime before removing its file.
                if os.name == 'nt':
                    from _ctypes import FreeLibrary
                    FreeLibrary(loaded._handle)
                else:
                    from _ctypes import dlclose
                    dlclose(loaded._handle)


def invoke(function, values, shared, old=None, *, address=None):
    if old is None: old = np.zeros(1, dtype=values.dtype)
    inputs = (ctypes.c_void_p * 1)(values.ctypes.data)
    outputs = (ctypes.c_void_p * 2)(shared.ctypes.data if address is None else address, old.ctypes.data)
    strides = (ctypes.c_int64 * 1)(1)
    return function(inputs, outputs, strides, None), old


class AtomicContractTests(unittest.TestCase):
    def test_all_memory_order_pairs(self):
        for success in ORDERS:
            for failure in ORDERS:
                if failure in FAILURE_ORDERS[success]:
                    validate_program(make_program('cas', order=success, failure=failure))
                else:
                    with self.assertRaises(ValueError): make_program('cas', order=success, failure=failure)
        for operation, allowed in (('load', {'relaxed', 'acquire', 'seq_cst'}),
                                   ('store', {'relaxed', 'release', 'seq_cst'})):
            for order in ORDERS:
                if order in allowed: validate_program(make_program(operation, order=order))
                else:
                    with self.assertRaises(ValueError): make_program(operation, order=order)

    def test_type_and_arity_checks(self):
        index, value = Value('i', 'i64'), Value('v', 'f32')
        bad = [lambda: atomic_instruction('add', value, value, result=value),
               lambda: atomic_instruction('cas', index, value, result=value),
               lambda: atomic_instruction('and', index, value, result=value),
               lambda: atomic_instruction('add', index, value, result=Value('r', 'f64')),
               lambda: atomic_instruction('add', index, value, result=Value('r', 'f16')),
               lambda: atomic_instruction('add', index, value),
               lambda: atomic_instruction('add', index, value, result=value, failure_order='relaxed'),
               lambda: atomic_instruction('add', index, value, result=value, output=True),
               lambda: atomic_instruction('add', index, value, result=value, order='consume'),
               lambda: atomic_instruction('bogus', index, value, result=value)]
        for case in bad:
            with self.assertRaises((TypeError, ValueError)): case()

    def test_program_rejects_hidden_writes_and_invalid_buffers(self):
        for change in ('plain_store', 'slot', 'dtype', 'symbolic', 'oversized', 'attrs', 'sme', 'fast', 'setup'):
            program = make_program()
            atom = program.body[-1].body[0]
            if change == 'plain_store':
                program.body.append(Instruction('store', args=(Value('zero', 'i64'), Value('first', 'i32')), attrs={'output': 0}))
            elif change == 'slot': atom.attrs['output'] = 2
            elif change == 'dtype': program.kernel = Kernel('bad', input_tensor('x', (1,), 'f32'))
            elif change == 'symbolic': program.kernel = Kernel('bad', input_tensor('x', ('N',), 'i32'))
            elif change == 'oversized': program.kernel = Kernel('bad', input_tensor('x', (2**62,), 'i32'))
            elif change == 'attrs': atom.attrs['unchecked'] = True
            elif change == 'sme': program.schedule = Schedule(matrix_engine='sme')
            elif change == 'fast': program.schedule = Schedule(math_mode='fast')
            elif change == 'setup': program.setup = [atom]
            for emitter in (CEmitter, LLVMEmitter):
                with self.subTest(change=change, emitter=emitter.__name__):
                    with self.assertRaises((TypeError, ValueError, NotImplementedError)): emitter().emit(program)

    def test_emission_and_vector_exit(self):
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        for operation in ('load', 'store', 'add', 'exchange', 'cas', 'min', 'max', 'and', 'or', 'xor'):
            program = make_program(operation, order='seq_cst')
            for emitter in (CEmitter, LLVMEmitter, VectorCEmitter, VectorLLVMEmitter):
                text = emitter().emit(program)
                self.assertIn('__atomic_' if 'CEmitter' in emitter.__name__ else 'atomic' if operation != 'cas' else 'cmpxchg', text)
                self.assertIn(str(ATOMIC_BOUNDS_STATUS), text)
                self.assertIn(str(ATOMIC_ALIGNMENT_STATUS), text)

    def test_fences(self):
        for order in ORDERS - {'relaxed'}:
            program = make_program()
            program.body.insert(0, atomic_instruction('fence', order=order))
            self.assertIn('__atomic_thread_fence', CEmitter().emit(program))
            self.assertIn('fence ' + order, LLVMEmitter().emit(program))
        with self.assertRaises(ValueError): atomic_instruction('fence', order='relaxed')


@unittest.skipUnless(HAVE_LLVM, 'optional LLVM verifier missing')
class AtomicLLVMVerificationTests(unittest.TestCase):
    def test_verify_operations_and_orders(self):
        from llvmlite import binding as llvm
        from aks.arm_codegen import VectorLLVMEmitter
        for dtype in ('i32', 'f32', 'f64'):
            for operation in ('load', 'store', 'add', 'exchange', 'cas'):
                for order in ORDERS:
                    try: program = make_program(operation, dtype, order=order)
                    except ValueError: continue
                    for emitter in (LLVMEmitter, VectorLLVMEmitter):
                        with self.subTest(dtype=dtype, op=operation, order=order, emitter=emitter):
                            llvm.parse_assembly(emitter().emit(program)).verify()

    def test_aarch64_atomic_instructions(self):
        from llvmlite import binding as llvm
        llvm.initialize_all_targets()
        llvm.initialize_all_asmprinters()
        target = llvm.Target.from_triple('aarch64-linux-gnu')
        for features in ('+lse', '-lse'):
            machine = target.create_target_machine(features=features)
            for operation in ('add', 'exchange', 'cas'):
                module = llvm.parse_assembly(LLVMEmitter().emit(make_program(operation)))
                module.triple = 'aarch64-linux-gnu'
                assembly = machine.emit_assembly(module)
                self.assertTrue(any(word in assembly for word in ('ldadd', 'swp', 'cas', 'ldaxr', 'ldxr')), assembly)


class AtomicHostChecks:
    def test_old_value_as_loop_carried_state(self):
        program = make_program(repeats=4)
        loop = program.body.pop()
        atom = loop.body[0]
        acc, result = Value('acc', 'i32'), Value('last_old', 'i32')
        program.body += [Instruction('reduce', result, (atom.result,),
            {'iv': loop.attrs['iv'], 'acc': acc, 'extent': 4, 'initial': 0}, [atom]),
            Instruction('store', args=(Value('zero', 'i64'), result), attrs={'output': 1})]
        with host_function(program, self.backend) as function:
            shared = np.array([0], dtype='i4')
            status, old = invoke(function, np.array([1, 0], 'i4'), shared)
            self.assertEqual(status, 0)
            self.assertEqual(shared[0], 4)
            self.assertEqual(old[0], 3)

    def test_integer_operations_and_old_values(self):
        cases = [('add', 7, 4, 11), ('exchange', 7, -4, -4), ('min', 7, -4, -4),
                 ('max', -4, 7, 7), ('and', 6, 3, 2), ('or', 6, 3, 7), ('xor', 6, 3, 5),
                 ('add', 2147483647, 1, -2147483648)]
        for operation, initial, value, expected in cases:
            with self.subTest(operation=operation), host_function(make_program(operation), self.backend) as function:
                shared = np.array([initial], dtype='i4')
                status, old = invoke(function, np.array([value, 0], dtype='i4'), shared)
                self.assertEqual(status, 0)
                self.assertEqual(old[0], initial)
                self.assertEqual(shared[0], expected)

    def test_load_store_and_strong_cas(self):
        for dtype, kind in (('i32', 'i4'), ('f32', 'f4'), ('f64', 'f8')):
            for operation in ('load', 'store', 'cas'):
                with self.subTest(dtype=dtype, operation=operation), host_function(
                        make_program(operation, dtype, order='seq_cst'), self.backend) as function:
                    shared, values = np.array([7], dtype=kind), np.array([7, 11], dtype=kind)
                    status, old = invoke(function, values, shared)
                    self.assertEqual(status, 0)
                    if operation != 'store': self.assertEqual(old[0], 7)
                    self.assertEqual(shared[0], 11 if operation == 'cas' else 7)
                    if operation == 'cas':
                        status, old = invoke(function, values, shared)
                        self.assertEqual(status, 0)
                        self.assertEqual(old[0], 11)
                        self.assertEqual(shared[0], 11)

    def test_float_cas_is_bitwise(self):
        for dtype, kind, bits, nan in (('f32', 'f4', 'u4', 0x7fc01234),
                                       ('f64', 'f8', 'u8', 0x7ff8000012345678)):
            with host_function(make_program('cas', dtype), self.backend) as function:
                shared = np.array([nan], dtype=bits).view(kind)
                values = np.array([nan, 0], dtype=bits).view(kind)
                status, old = invoke(function, values, shared)
                self.assertEqual(status, 0)
                self.assertEqual(old.view(bits)[0], nan)
                self.assertEqual(shared.view(bits)[0], 0)
                shared[0], values[0], values[1] = -0.0, 0.0, 3.0
                status, old = invoke(function, values, shared)
                self.assertEqual(status, 0)
                self.assertTrue(np.signbit(old[0]))
                self.assertTrue(np.signbit(shared[0]))

    def test_contention_and_unique_old_values(self):
        threads, iterations = 4, 4096
        for dtype, kind in (('i32', 'i4'), ('f32', 'f4'), ('f64', 'f8')):
            program = make_program('add', dtype, repeats=iterations)
            with self.subTest(dtype=dtype), host_function(program, self.backend) as function:
                shared, values = np.zeros(1, kind), np.array([1, 0], kind)
                start = threading.Barrier(threads)
                def worker(_):
                    start.wait(timeout=30)
                    return invoke(function, values, shared, np.empty(iterations, kind))
                with ThreadPoolExecutor(max_workers=threads) as pool:
                    results = list(pool.map(worker, range(threads)))
                self.assertEqual([status for status, _ in results], [0] * threads)
                self.assertEqual(shared[0], threads * iterations)
                np.testing.assert_array_equal(np.sort(np.concatenate([old for _, old in results])),
                                              np.arange(threads * iterations, dtype=kind))

    def test_invalid_addresses_mask_and_recovery(self):
        values, shared = np.array([1, 0], 'i4'), np.array([42], 'i4')
        for index in (-1, 1):
            with host_function(make_program(index=index), self.backend) as function:
                self.assertEqual(invoke(function, values, shared)[0], ATOMIC_BOUNDS_STATUS)
                self.assertEqual(shared[0], 42)
        with host_function(make_program(), self.backend) as function:
            for address in (0, shared.ctypes.data + 1):
                self.assertEqual(invoke(function, values, shared, address=address)[0], ATOMIC_ALIGNMENT_STATUS)
            self.assertEqual(invoke(function, values, shared)[0], 0)
            self.assertEqual(shared[0], 43)
        with host_function(make_program(extent=0), self.backend) as function:
            self.assertEqual(invoke(function, values, shared, address=0)[0], ATOMIC_BOUNDS_STATUS)
        with host_function(make_program(extent=0, masked=True), self.backend) as function:
            self.assertEqual(invoke(function, values, shared, address=0)[0], 0)


@unittest.skipUnless(HAVE_LLVM or NATIVE, 'optional host LLVM runtime or allocated compiler missing')
class AtomicLLVMHostTests(AtomicHostChecks, unittest.TestCase):
    backend = 'llvm'


@unittest.skipUnless(CC or NATIVE, 'host C compiler or allocated compiler missing')
class AtomicCHostTests(AtomicHostChecks, unittest.TestCase):
    backend = 'c'


if __name__ == '__main__': unittest.main()
