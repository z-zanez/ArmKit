"""Aligned lane groups must not become global constancy or ownership claims."""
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
def group_indices(count, kind):
    i = arange(count)
    if kind == 'modulo':
        return i % 64
    if kind == 'mask':
        return i & 63
    if kind == 'blocked':
        return (i // 64) * 128 + i % 64
    if kind == 'offset':
        return (i + 1) % 64
    if kind == 'duplicate':
        return i % 8
    return i


@kernel
def group_read(buffer, origin, values, mask, kind):
    return load(buffer, origin + group_indices(values.shape[-1], kind), mask=mask) + values


@kernel
def group_write(buffer, origin, values, mask, kind):
    return store(buffer, origin + group_indices(values.shape[-1], kind), values, mask=mask)


def source_update(buffer: Buffer, origin, values, mask, kind, reverse=False):
    if reverse:
        buffer = buffer[::-1]
    before = group_read(buffer, origin, values, mask, kind)
    group_write(buffer, origin, values, mask, kind)
    return before, group_read(buffer, origin, values, mask, kind)


def source_write(buffer: Buffer, origin, values, mask, kind):
    return group_write(buffer, origin, values, mask, kind)


def offsets_for(count, kind):
    indices = np.arange(count, dtype='i8')
    if kind in ('modulo', 'mask'):
        return indices % 64
    if kind == 'blocked':
        return (indices // 64) * 128 + indices % 64
    if kind == 'offset':
        return (indices + 1) % 64
    if kind == 'duplicate':
        return indices % 8
    return indices


def fixture(count=129, dtype='f32', kind='modulo', writing=False):
    source = group_write if writing else group_read
    return source.trace(buffer_input('buffer', (2*count+64,), dtype),
                        input_tensor('origin', (), 'i32'), input_tensor('values', (count,), dtype),
                        input_tensor('mask', (count,), 'bool'), kind)


@contextmanager
def previous_groups():
    with patch.object(IndexIncrementAnalysis, 'group_increment',
                      lambda self, node, axis, lanes: self.increment(node, axis)):
        yield


class IndexGroupTests(unittest.TestCase):
    def check(self, expression, lanes, **inputs):
        analysis = IndexIncrementAnalysis()
        delta = analysis.group_increment(expression, len(expression.shape)-1, lanes)
        if delta is not None:
            values = Kernel('independent_groups', expression).interpret(**inputs)[0].astype('i8')
            values = values.reshape(-1, values.shape[-1])
            for start in range(0, values.shape[-1], lanes):
                differences = np.diff(values[:, start:start+lanes], axis=-1)
                np.testing.assert_array_equal((differences+2**31) % 2**32-2**31, delta)
            facts = analysis._group_facts(expression, len(expression.shape)-1, lanes, 0)
            if facts is not None:
                np.testing.assert_array_equal(values[:, ::lanes] % facts.modulus, facts.residue)
        return delta

    def test_periodic_contiguity_and_constant_groups(self):
        i = arange(257)
        for lanes in (4, 8, 16, 32, 64):
            for expression, expected in ((i%64, 1), (i&63, 1), (i//64, 0),
                    (i>>6, 0), ((i//64)*128+i%64, 1), (((i%64)*8+3)//8, 1)):
                with self.subTest(lanes=lanes, op=expression.op):
                    self.assertEqual(self.check(expression, lanes), expected)
        facts = IndexIncrementAnalysis()
        self.assertIsNone(facts.increment(i//64, 0))
        self.assertIsNone(facts.increment(i%64, 0))
        self.assertFalse(facts.unique_lanes(i%64, 0, 16))
        self.assertTrue(facts.unique_lanes(i%64, 0, 16, group_size=16))
        self.assertFalse(facts.unique_lanes(i//64, 0, 16, group_size=16))

    def test_boundaries_unknown_offsets_and_non_power_two_groups(self):
        i = arange(257)
        origin = input_tensor('origin', (), 'i32')
        for expression in ((i+1)%64, i%8, (origin+i)%64, i%63):
            self.assertIsNone(IndexIncrementAnalysis().group_increment(expression, 0, 16))
        self.assertIsNone(IndexIncrementAnalysis().group_increment(i%64, 0, 12))
        self.assertEqual(self.check((i%64)+origin, 16, origin=np.array(2**31-5, 'i4')), 1)
        self.assertEqual(self.check((arange(257)+(2**31-64))%64, 16), 1)
        for lanes in (0, -1, True):
            with self.assertRaises(ValueError): IndexIncrementAnalysis().group_increment(i, 0, lanes)
        with self.assertRaises(ValueError): IndexIncrementAnalysis().unique_lanes(i, 0, 16, group_size=8)
        self.assertIsNone(IndexIncrementAnalysis().group_increment(i.cast('f32'), 0, 16))

    def test_broadcast_transpose_and_aligned_reshape(self):
        i = arange(256)%64
        self.assertEqual(self.check(i.reshape((4,64)), 16), 1)
        self.assertEqual(self.check(i.reshape((1,256)).broadcast_to((3,256)), 16), 1)
        view = i.reshape((4,64)).T
        self.assertEqual(IndexIncrementAnalysis().group_increment(view, 0, 16), 1)
        misaligned = (arange(260)%64).reshape((4,65))
        self.assertIsNone(IndexIncrementAnalysis().group_increment(misaligned, 1, 16))

    def test_random_compositions_and_modular_wrap(self):
        rng = np.random.default_rng(9153)
        for _ in range(160):
            i = arange(97)*int(rng.choice((-16,-3,-1,1,2,16,2**30)))
            i = i + int(rng.choice((-2**31,-64,-1,0,16,63,2**31-1)))
            divisor = int(rng.choice((1,2,4,8,16,64,128)))
            for expression in (i%divisor, i//divisor, i&(divisor-1),
                    ((i%divisor)*8+3)//8, (i//divisor)*128+i%divisor,
                    ((i%divisor)<<2)>>2):
                with np.errstate(over='ignore'):
                    self.check(expression, int(rng.choice((4,8,12,16,32))))

    def test_shared_read_write_lowering_and_unchanged_controls(self):
        from llvmlite import binding
        for bits in (128, 256, 512, 1024, 2048):
            for writing in (False, True):
                for kind in ('modulo', 'mask', 'blocked', 'control', 'offset'):
                    graph = fixture(kind=kind, writing=writing)
                    target = replace(TARGET, sve_bits=bits)
                    schedule = Schedule(matrix_engine='sve', tile=(1,bits//32,1))
                    with previous_groups():
                        old = lower_sve(graph, schedule, target)
                    new = lower_sve(graph, schedule, target)
                    if kind in ('modulo', 'mask', 'blocked'):
                        op = 'reference_vector_write' if writing else 'reference_vector_read'
                        accesses = [i for i in _walk(new.body) if i.op == op]
                        self.assertTrue(accesses)
                        self.assertTrue(all(i.attrs.get('contiguous') for i in accesses))
                        self.assertEqual(new.workspace_bytes, old.workspace_bytes)
                    for emitter in (VectorCEmitter, VectorLLVMEmitter):
                        code = emitter().emit(new)
                        if kind in ('control', 'offset'):
                            self.assertEqual(code, emitter().emit(old))
                        if emitter is VectorLLVMEmitter:
                            binding.parse_assembly(code).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeIndexGroupTests(unittest.TestCase):
    def test_reads_writes_replay_masks_and_exports(self):
        from aks import jit, load_function
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        backend = os.environ['AKS_INDEX_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'index-groups'
        root.mkdir(parents=True, exist_ok=False)
        compiler, records = Compiler(), []
        for kind in ('modulo', 'mask', 'blocked', 'offset', 'duplicate'):
            for dtype in ('f4', 'i4', 'f2'):
                for reverse in (False, True):
                    storage = guarded_empty((322,), dtype)
                    data = storage.array[::-1] if reverse else storage.array
                    data[:] = np.arange(322)%7
                    values = (np.arange(129)%11).astype(dtype)
                    offsets = offsets_for(129, kind)-3
                    mask = (offsets >= 0) & (offsets < 322) & (np.arange(129)%3 != 0)
                    with jit(source_update, compiler=compiler, backend=backend) as source:
                        call = source.prepare(storage.array, np.array(-3, 'i4'), values, mask, kind, reverse)
                        for _ in range(2):
                            wanted = data.copy()
                            before = np.zeros(129, dtype=dtype)
                            before[mask] = data[offsets[mask]]
                            for i in range(129):
                                if mask[i]: wanted[offsets[i]] = values[i]
                            after = np.zeros(129, dtype=dtype)
                            after[mask] = wanted[offsets[mask]]
                            actual = call()
                            np.testing.assert_array_equal(actual[0], before+values)
                            np.testing.assert_array_equal(actual[1], after+values)
                            np.testing.assert_array_equal(data, wanted)
                            storage.check()
                            values[:] += 1
                        if dtype == 'f4' and not reverse and kind in ('modulo','blocked'):
                            destination = call.export(root/(kind+'-'+backend))
                            with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('AOT compiled')):
                                with load_function(destination) as loaded:
                                    before = np.zeros(129, dtype=dtype)
                                    before[mask] = data[offsets[mask]]
                                    wanted = data.copy()
                                    for i in range(129):
                                        if mask[i]: wanted[offsets[i]] = values[i]
                                    after = np.zeros(129, dtype=dtype)
                                    after[mask] = wanted[offsets[mask]]
                                    actual = loaded(storage.array, np.array(-3, 'i4'), values, mask, kind, reverse)
                                    np.testing.assert_array_equal(actual[0], before+values)
                                    np.testing.assert_array_equal(actual[1], after+values)
                                    np.testing.assert_array_equal(data, wanted)
                            storage.check()
                    records.append(dict(kind=kind, dtype=dtype, reverse=reverse, passed=True))
        (root/'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2)+'\n')

    def test_failed_chunk_preserves_prefix_and_replay(self):
        from aks import jit
        backend = os.environ['AKS_INDEX_BACKEND']
        for kind in ('modulo', 'mask', 'blocked', 'offset', 'duplicate'):
            data = np.zeros(322, dtype='i4')
            values = np.arange(129, dtype='i4')+1
            offsets = offsets_for(129, kind)+317
            mask = np.ones(129, dtype=bool)
            wanted = data.copy()
            for i in range(129):
                if offsets[i] >= len(data):
                    break
                wanted[offsets[i]] = values[i]
            with jit(source_write, backend=backend) as source:
                call = source.prepare(data, np.array(317, 'i4'), values, mask, kind)
                with self.assertRaises(RuntimeError): call()
                np.testing.assert_array_equal(data, wanted)
                mask[:] = offsets < len(data)
                for i in range(129):
                    if mask[i]: wanted[offsets[i]] = values[i]
                call()
                np.testing.assert_array_equal(data, wanted)


if __name__ == '__main__':
    unittest.main()
