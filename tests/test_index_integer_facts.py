"""Integer range facts preserve modular semantics and enable shared SVE accesses."""
from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Buffer, Kernel, Schedule, arange, input_tensor, kernel, load, store
from aks.access_analysis import IndexIncrementAnalysis
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.atomic_memory import _walk
from aks.source_memory import buffer_input
from test_auto_schedule import TARGET


@kernel
def indices(count, kind):
    index = arange(count)
    if kind == 'division':
        return (index*8+3)//8
    if kind == 'modulo':
        return index % (count+7)
    if kind == 'shift':
        return (index << 2) >> 2
    if kind == 'xor':
        return (index ^ -1) ^ -1
    return index


@kernel
def read_indexed(buffer, origin, values, mask, kind):
    return load(buffer, origin+indices(values.shape[-1], kind), mask=mask) + values


@kernel
def write_indexed(buffer, origin, values, mask, kind):
    return store(buffer, origin+indices(values.shape[-1], kind), values, mask=mask)


def fixture(count=37, dtype='f32', kind='division', writing=False):
    source = write_indexed if writing else read_indexed
    return source.trace(buffer_input('buffer', (count+7,), dtype), input_tensor('origin', (), 'i32'),
                        input_tensor('values', (count,), dtype), input_tensor('mask', (count,), 'bool'), kind)


def source_update(buffer: Buffer, origin, values, mask, kind, reverse=False):
    if reverse:
        buffer = buffer[::-1]
    before = read_indexed(buffer, origin, values, mask, kind)
    write_indexed(buffer, origin, values, mask, kind)
    return before, read_indexed(buffer, origin, values, mask, kind)


def source_write(buffer: Buffer, origin, values, mask, kind):
    return write_indexed(buffer, origin, values, mask, kind)


def payload_write(buffer: Buffer, values, divisors, shifts, mask):
    return store(buffer, arange(values.shape[0]),
                 values//divisors + values%divisors + (values << shifts), mask=mask)


@contextmanager
def previous_facts():
    with patch.object(IndexIncrementAnalysis, '_integer_increment', return_value=None), \
            patch('aks.sve_reference.INTEGER_OPS', frozenset()):
        yield


class IntegerIndexFactsTests(unittest.TestCase):
    def test_quotient_remainder_shifts_and_mask_deltas(self):
        i = arange(-37, 38)
        for value, expected in (((i*8+3)//8, 1), ((i*8+3)//-8, -1),
            ((i*8)%8, 0), ((i+40)%128, 1), (i//0, 0), (i%0, 1),
            ((i << 2) >> 2, 1), (i << -31, 2), (i >> 32, 1),
            ((i*8) & 7, 0), (i | -1, 0), (i ^ -1, -1), (i & -1, 1),
            (i | 0, 1), (i ^ 0, 1), (i%3, None), (i//3, None)):
            with self.subTest(op=value.op, expected=expected):
                self.assertEqual(IndexIncrementAnalysis().increment(value, 0), expected)
                if expected is not None:
                    actual = Kernel('facts', value).interpret()[0].astype('i8')
                    differences = (np.diff(actual)+2**31) % 2**32 - 2**31
                    np.testing.assert_array_equal(differences, expected)

    def test_wrap_boundaries_are_not_nonwrapping_division(self):
        origin = input_tensor('origin', (), 'i32')
        value = origin+arange(37)*8
        facts = IndexIncrementAnalysis()
        self.assertIsNone(facts.increment(value//8, 0))
        self.assertIsNone(facts.increment(value >> 3, 0))
        self.assertEqual(facts.increment(value % -8, 0), 0)
        self.assertIsNone(facts.increment(value % 3, 0))
        for start in (-2**31, -2**31+9, -9, 0, 2**31-9, 2**31-1):
            for divisor in (-2**31, -8, -3, -1, 0, 1, 3, 8, 2**31-1):
                for result in (value//divisor, value%divisor):
                    step = facts.increment(result, 0)
                    if step is not None:
                        with np.errstate(over='ignore'):
                            actual = Kernel('wrap', result).interpret(origin=np.array(start, 'i4'))[0].astype('i8')
                        np.testing.assert_array_equal((np.diff(actual)+2**31) % 2**32 - 2**31, step)

    def test_independent_random_finite_differences(self):
        rng = np.random.default_rng(1284)
        for _ in range(160):
            value = arange(-19, 20)*int(rng.choice((-1024, -16, -3, 0, 1, 3, 8, 2**30)))
            value = value+int(rng.choice((-2**31, -33, 0, 7, 2**31-1)))
            constant = int(rng.choice((-32, -8, -1, 0, 1, 3, 8, 31, 32)))
            expressions = (value//constant, value%constant, value<<constant,
                           value>>constant, value & constant, value | constant, value ^ constant)
            for expression in expressions:
                step = IndexIncrementAnalysis().increment(expression, 0)
                if step is not None:
                    with np.errstate(over='ignore'):
                        actual = Kernel('random_facts', expression).interpret()[0].astype('i8')
                    np.testing.assert_array_equal((np.diff(actual)+2**31) % 2**32 - 2**31, step)

    def test_shared_facts_reach_both_memory_consumers_and_emitters(self):
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for bits in (128, 256, 512):
            for writing in (False, True):
                for kind in ('division', 'modulo', 'shift', 'xor'):
                    value = fixture(kind=kind, writing=writing)
                    program = lower_sve(value, Schedule(matrix_engine='sve', tile=(1,bits//32,1)),
                                        replace(TARGET, sve_bits=bits))
                    op = 'reference_vector_write' if writing else 'reference_vector_read'
                    accesses = [i for i in _walk(program.body) if i.op == op]
                    self.assertTrue(accesses, (bits, writing, kind))
                    self.assertTrue(all(i.attrs.get('contiguous') for i in accesses))
                    VectorCEmitter().emit(program)
                    module = binding.parse_assembly(VectorLLVMEmitter().emit(program))
                    module.verify()
                    self.assertTrue(machine.emit_object(module))

    def test_existing_linear_sources_and_duplicate_stores_stay_unchanged(self):
        for writing in (False, True):
            value = fixture(kind='control', writing=writing)
            schedule = Schedule(matrix_engine='sve', tile=(1,32,1))
            with previous_facts():
                old = lower_sve(value, schedule, TARGET)
            new = lower_sve(value, schedule, TARGET)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(old), emitter().emit(new))
        self.assertFalse(IndexIncrementAnalysis().unique_lanes((arange(37)*8)&7, 0, 16))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeIntegerIndexFactsTests(unittest.TestCase):
    def test_read_write_layouts_masks_failures_and_exports(self):
        from aks import jit, load_function
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        backend = os.environ['AKS_INDEX_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'integer-index'
        root.mkdir(parents=True, exist_ok=False)
        compiler, records = Compiler(), []
        for kind in ('division', 'modulo', 'shift', 'xor'):
            with jit(source_update, compiler=compiler, backend=backend) as source:
                for dtype in ('f4', 'i4', 'f2'):
                    for reverse in (False, True):
                        storage = guarded_empty((44,), dtype)
                        data = storage.array[::-1] if reverse else storage.array
                        data[:] = np.arange(44) % 7
                        origin = np.array(-3, 'i4')
                        values = (np.arange(37) % 3).astype(dtype)
                        offsets = np.arange(37)-3
                        mask = (offsets >= 0) & (offsets < 44) & (np.arange(37)%3 != 0)
                        prepared = source.prepare(storage.array, origin, values, mask, kind, reverse)
                        for _ in range(2):
                            before = np.zeros(37, dtype=dtype)
                            before[mask] = data[offsets[mask]]
                            expected_before = before+values
                            expected_data = data.copy()
                            expected_data[offsets[mask]] = values[mask]
                            expected_after = np.where(mask, values, 0)+values
                            actual = prepared()
                            np.testing.assert_array_equal(actual[0], expected_before)
                            np.testing.assert_array_equal(actual[1], expected_after)
                            np.testing.assert_array_equal(data, expected_data)
                            storage.check()
                            values *= -1
                        if dtype == 'f4' and not reverse:
                            path = prepared.export(root/(kind+'-function'))
                            with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('export compiled')):
                                with load_function(path) as restored:
                                    saved = data.copy()
                                    expected = tuple(a.copy() for a in source(storage.array, origin, values, mask, kind, reverse))
                                    data[:] = saved
                                    actual = restored(storage.array, origin, values, mask, kind, reverse)
                                    for a, b in zip(actual, expected):
                                        np.testing.assert_array_equal(a, b)
                                    storage.check()
                        records.append(dict(kind=kind, dtype=dtype, reverse=reverse, passed=True))
            with jit(source_write, compiler=compiler, backend=backend) as source:
                initial = np.zeros(44, 'i4')
                expected = initial.copy()
                origin, values, mask = np.array(40, 'i4'), np.arange(37, dtype='i4')+1, np.ones(37, bool)
                value = fixture(dtype='i32', kind=kind, writing=True)
                with self.assertRaises(RuntimeError):
                    value.interpret(buffer=expected, origin=origin, values=values, mask=mask)
                call = source.prepare(initial, origin, values, mask, kind)
                with self.assertRaises(RuntimeError):
                    call()
                np.testing.assert_array_equal(initial, expected)
                mask[:] = np.arange(37)+40 < 44
                call()
                np.testing.assert_array_equal(initial, expected)
        (root/'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2)+'\n')

    def test_integer_payload_total_semantics(self):
        from aks import jit
        backend = os.environ['AKS_INDEX_BACKEND']
        for dtype in ('i1', 'u1', 'i4'):
            limits = np.iinfo(dtype)
            values = np.resize(np.array([limits.min, 0, 1, limits.max], dtype=dtype), 37)
            divisors = np.resize(np.array([limits.max, 0, 3, 7], dtype=dtype), 37)
            shifts = np.resize(np.array([0, 1, 8, 31], dtype=dtype), 37)
            mask = np.arange(37)%3 != 1
            expected = np.zeros(37, dtype=dtype)
            with jit(payload_write, backend=backend) as source:
                compiled = source.compile(expected, values, divisors, shifts, mask)
                graph = kernel(payload_write).trace(buffer_input('buffer', (37,),
                    {'i1':'i8','u1':'u8','i4':'i32'}[dtype]),
                    input_tensor('values', (37,), {'i1':'i8','u1':'u8','i4':'i32'}[dtype]),
                    input_tensor('divisors', (37,), {'i1':'i8','u1':'u8','i4':'i32'}[dtype]),
                    input_tensor('shifts', (37,), {'i1':'i8','u1':'u8','i4':'i32'}[dtype]),
                    input_tensor('mask', (37,), 'bool'))
                graph.interpret(buffer=expected, values=values, divisors=divisors, shifts=shifts, mask=mask)
                actual = np.zeros_like(expected)
                compiled.prepare(actual, values, divisors, shifts, mask)()
                np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    unittest.main()
