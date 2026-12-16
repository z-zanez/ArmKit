"""Caller-owned input storage in shared IR; no public mutable source API yet."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import math
import threading
import unittest

import numpy as np

from aks import Kernel, input_tensor
from aks.atomic_memory import (ATOMIC_ALIGNMENT_STATUS, ATOMIC_BOUNDS_STATUS,
    ATOMIC_LAYOUT_STATUS, BufferRef, atomic_instruction, validate_program)
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import Instruction, Value
from test_atomic_memory import CC, HAVE_LLVM, NATIVE, host_function, make_program


def input_program(operation='add', dtype='i32', *, shape=(1,), index=0,
                  repeats=1, masked=False):
    program = make_program(operation, dtype, order='seq_cst', index=index,
                           repeats=repeats, masked=masked)
    values = program.kernel.inputs[0]
    shared = input_tensor('shared', shape, dtype)
    program.kernel = Kernel('input_atomic',
        (shared.reshape((math.prod(shape),)).sum() + values.sum()).broadcast_to((repeats,)))
    program.stride_count = len(shape) + 1
    def rewrite(instructions):
        for ins in instructions:
            if ins.op.startswith('atomic_') and ins.op != 'atomic_fence':
                ins.attrs.pop('output')
                ins.attrs['input'] = 0
            elif ins.op == 'load': ins.attrs['input'] = 1
            elif ins.op == 'store': ins.attrs['output'] = 0
            rewrite(ins.body)
    rewrite(program.body)
    return program


def invoke_input(function, shared, values, old=None, *, address=None, strides=None):
    if old is None: old = np.full(1, -99, dtype=values.dtype)
    inputs = (ctypes.c_void_p * 2)(shared.ctypes.data if address is None else address,
                                 values.ctypes.data)
    outputs = (ctypes.c_void_p * 1)(old.ctypes.data)
    if strides is None: strides = [stride // shared.itemsize for stride in shared.strides]
    abi_strides = (ctypes.c_int64 * (len(strides) + 1))(*strides, 1)
    return function(inputs, outputs, abi_strides, None), old


class AtomicBufferContractTests(unittest.TestCase):
    def test_reference_and_summary(self):
        index, value = Value('index', 'i64'), Value('value', 'i32')
        ins = atomic_instruction('add', index, value, result=value,
                                 buffer=BufferRef('input', 2))
        self.assertEqual(ins.attrs, {'input': 2, 'order': 'acq_rel'})
        for kind, slot in (('workspace', 0), ('input', True), ('input', -1), ('output', 1.0)):
            with self.assertRaises(ValueError): BufferRef(kind, slot)
        with self.assertRaises(ValueError):
            atomic_instruction('add', index, value, result=value, output=0,
                               buffer=BufferRef('input', 0))
        with self.assertRaises(TypeError):
            atomic_instruction('add', index, value, result=value, buffer=('input', 0))
        for operation, reads, writes in (('load', True, False), ('store', False, True),
                                         ('add', True, True), ('cas', True, True)):
            plan = validate_program(input_program(operation, shape=(2, 1, 3)))
            access = plan[BufferRef('input', 0)]
            self.assertEqual((access.dtype, access.count, access.reads, access.writes),
                             ('i32', 6, reads, writes))
            self.assertEqual(access.strides, ((0, 3), (2, 1)))

    def test_summary_unions_effects(self):
        program = input_program('store')
        index = Value('offset', 'i64')
        program.body.append(atomic_instruction('load', index, result=Value('last', 'i32'),
                            buffer=BufferRef('input', 0), order='acquire'))
        access = validate_program(program)[BufferRef('input', 0)]
        self.assertTrue(access.reads and access.writes)

    def test_rejects_ordinary_reads_and_packing(self):
        from aks.preparation import validate_preparations
        for setup in (False, True):
            program = input_program()
            ordinary = Instruction('load', Value('cached', 'i32'),
                                   (Value('zero', 'i64'),), {'input': 0})
            (program.setup if setup else program.body).append(ordinary)
            for emitter in (CEmitter, LLVMEmitter):
                with self.subTest(setup=setup, emitter=emitter.__name__):
                    with self.assertRaisesRegex(ValueError, 'ordinary accesses'):
                        emitter().emit(program)
            with self.assertRaisesRegex(ValueError, 'ordinary accesses'):
                validate_preparations(program)

    def test_input_output_slot_namespaces_are_distinct(self):
        program = input_program()
        index, old = Value('offset', 'i64'), Value('observed_output', 'i32')
        output = atomic_instruction('load', index, result=old, output=0, order='acquire')
        program.body[-1].body[-1] = output
        plan = validate_program(program)
        self.assertEqual(set(plan), {BufferRef('input', 0), BufferRef('output', 0)})
        self.assertTrue(plan[BufferRef('input', 0)].writes)
        self.assertFalse(plan[BufferRef('output', 0)].writes)
        for emitter in (CEmitter, LLVMEmitter): emitter().emit(program)

    @unittest.skipUnless(HAVE_LLVM, 'optional LLVM verifier missing')
    def test_aarch64_input_atomic_instructions(self):
        from llvmlite import binding as llvm
        llvm.initialize_all_targets()
        llvm.initialize_all_asmprinters()
        target = llvm.Target.from_triple('aarch64-linux-gnu')
        for features in ('+lse', '-lse'):
            machine = target.create_target_machine(features=features)
            for operation in ('add', 'exchange', 'cas'):
                module = llvm.parse_assembly(LLVMEmitter().emit(input_program(operation, shape=(2, 3))))
                module.verify()
                module.triple = 'aarch64-linux-gnu'
                assembly = machine.emit_assembly(module)
                self.assertTrue(any(word in assembly for word in ('ldadd', 'swp', 'cas', 'ldaxr', 'ldxr')), assembly)

    def test_identity_and_stride_validation(self):
        for change in ('both', 'missing', 'range', 'bool', 'strides'):
            program = input_program()
            atom = program.body[-1].body[0]
            if change == 'both': atom.attrs['output'] = 0
            elif change == 'missing': atom.attrs.pop('input')
            elif change == 'range': atom.attrs['input'] = 2
            elif change == 'bool': atom.attrs['input'] = True
            else: program.stride_count = 0
            for emitter in (CEmitter, LLVMEmitter):
                with self.subTest(change=change, emitter=emitter.__name__):
                    with self.assertRaises(ValueError): emitter().emit(program)

    def test_c_pointer_qualifiers_and_vector_exits(self):
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        for operation in ('load', 'store', 'add'):
            program = input_program(operation, shape=(2, 3))
            for emitter in (CEmitter, VectorCEmitter):
                source = emitter().emit(program)
                prefix = 'const ' if operation == 'load' else ''
                self.assertIn(f'  {prefix}void *arg_input_0 = inputs[0];', source)
                self.assertIn('  const void *arg_input_1 = inputs[1];', source)
                self.assertIn(str(ATOMIC_LAYOUT_STATUS), source)
            for emitter in (LLVMEmitter, VectorLLVMEmitter):
                source = emitter().emit(program)
                self.assertIn(str(ATOMIC_LAYOUT_STATUS), source)
                if HAVE_LLVM:
                    from llvmlite import binding as llvm
                    llvm.parse_assembly(source).verify()


class InputAtomicExecutionChecks:
    def test_nonfirst_input_and_stride_offsets(self):
        program = input_program(shape=(2, 3), index=5)
        shared, values = program.kernel.inputs
        program.kernel = Kernel('second_input_atomic',
            (values.sum() + shared.reshape((6,)).sum()).broadcast_to((1,)))
        for ins in program.body:
            if ins.op == 'load': ins.attrs['input'] = 0
        program.body[-1].body[0].attrs['input'] = 1
        self.assertEqual(validate_program(program)[BufferRef('input', 1)].strides, ((1, 3), (2, 1)))
        shared, values, old = np.full((2, 3), 4, 'i4'), np.array([2, 0], 'i4'), np.zeros(1, 'i4')
        inputs = (ctypes.c_void_p * 2)(values.ctypes.data, shared.ctypes.data)
        outputs = (ctypes.c_void_p * 1)(old.ctypes.data)
        with host_function(program, self.backend) as function:
            self.assertEqual(function(inputs, outputs, (ctypes.c_int64 * 3)(1, 1, 2), None), ATOMIC_LAYOUT_STATUS)
            self.assertTrue(np.all(shared == 4))
            self.assertEqual(function(inputs, outputs, (ctypes.c_int64 * 3)(1, 3, 1), None), 0)
            self.assertEqual(shared.flat[5], 6)
            self.assertEqual(old[0], 4)

    def test_operations_on_input_storage(self):
        for dtype, kind in (('i32', 'i4'), ('f32', 'f4'), ('f64', 'f8')):
            for operation, expected in (('load', 7), ('store', 7), ('add', 14),
                                         ('exchange', 7), ('cas', 11)):
                with self.subTest(dtype=dtype, operation=operation), host_function(
                        input_program(operation, dtype, shape=(2, 3), index=4), self.backend) as function:
                    shared, values = np.full((2, 3), 7, kind), np.array([7, 11], kind)
                    status, old = invoke_input(function, shared, values)
                    self.assertEqual(status, 0)
                    self.assertEqual(old[0], -99 if operation == 'store' else 7)
                    expected_buffer = np.full((2, 3), 7, kind)
                    expected_buffer.flat[4] = expected
                    np.testing.assert_array_equal(shared, expected_buffer)

    def test_layout_guards_and_recovery(self):
        program = input_program(shape=(2, 3), index=4)
        shared, values = np.full((2, 3), 7, 'i4'), np.array([1, 0], 'i4')
        with host_function(program, self.backend) as function:
            for strides in ((1, 2), (3, 2), (-3, 1), (0, 1)):
                status, old = invoke_input(function, shared, values, strides=strides)
                self.assertEqual(status, ATOMIC_LAYOUT_STATUS)
                self.assertEqual(old[0], -99)
                self.assertTrue(np.all(shared == 7))
            for address in (0, shared.ctypes.data + 1):
                status, _ = invoke_input(function, shared, values, address=address)
                self.assertEqual(status, ATOMIC_ALIGNMENT_STATUS)
            self.assertEqual(invoke_input(function, shared, values)[0], 0)
            self.assertEqual(shared.flat[4], 8)

    def test_singletons_and_scalar_buffers(self):
        for shape, strides in (((1, 2, 1, 3), (0, 3, -17, 1)), ((), ())):
            shared, values = np.full(shape, 3, 'i4'), np.array([1, 0], 'i4')
            with host_function(input_program(shape=shape), self.backend) as function:
                status, old = invoke_input(function, shared, values, strides=strides)
                self.assertEqual(status, 0)
                self.assertEqual(shared.flat[0], 4)
                self.assertEqual(old[0], 3)

    def test_mask_and_empty_bounds(self):
        shared, values = np.empty(0, 'i4'), np.array([1, 0], 'i4')
        for masked in (False, True):
            with host_function(input_program(shape=(0,), masked=masked), self.backend) as function:
                status, old = invoke_input(function, shared, values, address=0)
                self.assertEqual(status, 0 if masked else ATOMIC_BOUNDS_STATUS)
                self.assertEqual(old[0], -99)
        for index in (-1, 6):
            with host_function(input_program(shape=(2, 3), index=index), self.backend) as function:
                status, _ = invoke_input(function, np.zeros((2, 3), 'i4'), values)
                self.assertEqual(status, ATOMIC_BOUNDS_STATUS)

    def test_contention_returns_all_old_values(self):
        threads, iterations = 4, 2048
        for dtype, kind in (('i32', 'i4'), ('f32', 'f4'), ('f64', 'f8')):
            program = input_program(dtype=dtype, repeats=iterations)
            with host_function(program, self.backend) as function:
                shared, values = np.zeros(1, kind), np.array([1, 0], kind)
                barrier = threading.Barrier(threads)
                def worker(_):
                    barrier.wait(timeout=30)
                    return invoke_input(function, shared, values, np.empty(iterations, kind))
                with ThreadPoolExecutor(max_workers=threads) as pool:
                    results = list(pool.map(worker, range(threads)))
                self.assertEqual([status for status, _ in results], [0] * threads)
                self.assertEqual(shared[0], threads * iterations)
                np.testing.assert_array_equal(np.sort(np.concatenate([old for _, old in results])),
                                              np.arange(threads * iterations, dtype=kind))


@unittest.skipUnless(HAVE_LLVM or NATIVE, 'host LLVM runtime or allocated compiler missing')
class InputAtomicLLVMTests(InputAtomicExecutionChecks, unittest.TestCase):
    backend = 'llvm'


@unittest.skipUnless(CC or NATIVE, 'host C compiler or allocated compiler missing')
class InputAtomicCTests(InputAtomicExecutionChecks, unittest.TestCase):
    backend = 'c'


if __name__ == '__main__': unittest.main()
