import ctypes
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Buffer, load, program_id
from aks.cpp import compile_native
from aks.runtime import Compiler


def energy(offsets: Buffer, keys: Buffer, field: Buffer, bias: Buffer):
    row = program_id(0)
    begin = load(offsets, row)
    end = load(offsets, row + 1)
    total = load(bias, row)
    for i in range(begin, end):
        k = load(keys, i)
        v = load(field, k)
        total = total + (v * v - v)
    return total


def segments_with_gap(offsets: Buffer, field: Buffer):
    row = program_id(0)
    start = load(offsets, row)
    stop = load(offsets, row + 2)
    total = (start-start).cast('f32')
    for i in range(start, stop):
        total = total + load(field, i)
    return total


class SegmentDependencies(unittest.TestCase):
    def test_bounds_must_describe_adjacent_independent_segments(self):
        from aks import kernel
        from aks.grid_context import grid_scope
        from aks.segment_interleave import plan_segments
        from aks.source_memory import buffer_input
        meta = dict(abi=2, schedule={'matrix_engine':'sve'}, target={'sve_bits':512})
        with grid_scope((6,)):
            offsets = buffer_input('offsets', (8,), 'i32')
            field = buffer_input('field', (63,), 'f32')
            good = kernel(energy).trace(offsets, buffer_input('keys', (33,), 'i32'),
                                        field, buffer_input('bias', (6,), 'f32'))
            other = kernel(segments_with_gap).trace(offsets, field)
        self.assertIsNotNone(plan_segments(good, (6,), meta))
        self.assertIsNone(plan_segments(other, (6,), meta))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires the native Arm toolchain')
class CheckedRangeFold(unittest.TestCase):
    def test_prepared_and_managed_cancellation_between_adjacent_outputs(self):
        from aks import jit
        from aks.worker_range import compile_worker
        p, i64, u64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64
        offsets = np.arange(65, dtype='i4') * 17
        keys = np.arange(offsets[-1], dtype='i4') % 9
        field = np.arange(9, dtype='f4')
        bias = np.arange(64, dtype='f4')
        arrays = [offsets, keys, field, bias]
        expected = bias + (field[keys]**2-field[keys]).reshape(64,17).sum(axis=1)
        for backend in ('llvm','c'):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp, \
                 jit(energy, backend=backend, compiler=Compiler(cache_dir=tmp)) as fn:
                compiled = fn[(64,)].compile(*arrays)
                np.testing.assert_array_equal(compiled(*arrays), expected)
                path, _, plan = compile_worker(compiled, managed=True)
                self.assertEqual(plan.scratch_stride,0)
                worker = ctypes.CDLL(str(path)).armkit_run_grid_partition
                callback = ctypes.CFUNCTYPE(ctypes.c_int, p)
                worker.argtypes = [ctypes.POINTER(p), ctypes.POINTER(p),ctypes.POINTER(i64),p,
                                   ctypes.c_uint32,ctypes.c_uint32,callback,p,ctypes.POINTER(u64)]
                worker.restype = ctypes.c_int
                names = [n.attr('name') for n in compiled.kernel.inputs if n.op=='buffer_input']
                inputs = (p*4)(*(arrays[int(n.removeprefix('_aks_arg_'))].ctypes.data for n in names))
                steps = iter([0,1])
                out = np.full_like(bias,-99)
                completed = u64(0)
                rc = worker(inputs,(p*1)(out.ctypes.data),(i64*4)(1,1,1,1),None,0,1,
                            callback(lambda _: next(steps)),None,ctypes.byref(completed))
                self.assertEqual((rc,completed.value),(0,1))
                self.assertEqual(out[0],expected[0])
                self.assertTrue(np.all(out[1:]==-99))
    def test_widths_tails_errors_and_rebinding(self):
        self.check_fold(paired=False)

    def test_paired_gathers_preserve_order_and_failure_boundaries(self):
        self.check_fold(paired=True)

    def check_fold(self, *, paired):
        from aks.atomic_memory import ATOMIC_BOUNDS_STATUS, ATOMIC_ALIGNMENT_STATUS, ATOMIC_LAYOUT_STATUS
        from aks import Target
        if 'sve' not in Target.host().features:
            self.skipTest('requires SVE')
        p = ctypes.c_void_p
        offsets = np.array([0, 0, 1, 8, 17, 54, 91], 'i4')
        keys = np.arange(offsets[-1], dtype='i4') * 23 % 43
        for dtype in ('f32','f64'):
            ft = np.dtype('f4' if dtype == 'f32' else 'f8')
            field = np.linspace(-2, 3, 43, dtype=ft)
            bias = np.array([-0., 1., 1e10, -1e-7, -3., 4.], dtype=ft)
            arrays = dict(offsets=offsets,keys=keys,field=field,bias=bias)
            for backend in ('c','llvm'):
                with self.subTest(dtype=dtype, backend=backend), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    schema = {k:dict(shape=list(v.shape),dtype='i32' if v.dtype.kind=='i' else dtype)
                              for k,v in arrays.items()}
                    spec = root/'spec.json'
                    spec.write_text(json.dumps(dict(arguments=schema, grid=[6], workers=1, backend=backend)))
                    cache = 64 if paired else 65536
                    with patch('aks.cache_locality.private_l2_bytes', return_value=cache):
                        package = compile_native(__file__,'energy',spec,root/'worker',worker=True,
                                                 compiler=Compiler(cache_dir=root/'cache'))
                    meta = json.loads((package/'worker.json').read_text())
                    sources = list((root/'cache').rglob('kernel.'+('c' if backend=='c' else 'll')))
                    marker = 'svadda_'+dtype if backend=='c' else 'llvm.aarch64.sve.fadda'
                    # A paired main loop contains two sums, followed by a
                    # single-vector epilogue. Count calls, excluding declarations.
                    call = marker if backend == 'c' else f'call {("float" if dtype == "f32" else "double")} @{marker}'
                    leaves = [path.read_text() for path in sources if 'armkit_run_worker' not in path.read_text()]
                    self.assertEqual(max(source.count(call) for source in leaves), 3 if paired else 1)
                    if backend == 'c':
                        self.assertTrue(any('aks_interleaved_range' in path.read_text() for path in sources))
                    worker = ctypes.CDLL(str(package/meta['library'])).armkit_run_range
                    worker.argtypes = [ctypes.POINTER(p), ctypes.POINTER(p),ctypes.POINTER(ctypes.c_int64),
                                       p,ctypes.c_uint64,ctypes.c_uint64]
                    worker.restype = ctypes.c_int
                    names = [x['argument'] for x in meta['inputs']]
                    inputs = (p*4)(*(arrays[k].ctypes.data for k in names))
                    strides = (ctypes.c_int64*4)(1,1,1,1)
                    out = np.empty_like(bias)
                    outputs = (p*1)(out.ctypes.data)
                    scratch = np.empty(meta['workspace_bytes_per_worker']+64, 'u1')
                    addr = (scratch.ctypes.data+63)&~63
                    def call(first=0,last=6):
                        return worker(inputs,outputs,strides,addr,first,last)
                    expected = bias.copy()
                    for j in range(6):
                        for i in range(offsets[j],offsets[j+1]):
                            v=field[keys[i]]
                            expected[j] += v*v-v
                    self.assertEqual(call(), 0)
                    np.testing.assert_array_equal(out.view('u1'), expected.view('u1'))
                    for bad in (-1, len(field)):
                        for position, row in ((9, 3), (40, 4), (55, 5), (90, 5)):
                            saved = keys[position]
                            keys[position] = bad
                            out.fill(-999.)
                            try:
                                self.assertEqual(call(), ATOMIC_BOUNDS_STATUS)
                                np.testing.assert_array_equal(out[:row], expected[:row])
                                self.assertTrue(np.all(out[row:]==-999.))
                            finally:
                                keys[position] = saved
                    # Invalid/unread descriptors must be diagnosed at the same iteration as before.
                    slot = names.index('field')
                    inputs[slot] = None
                    self.assertEqual(call(0,1),0)
                    self.assertEqual(call(1,2),ATOMIC_ALIGNMENT_STATUS)
                    inputs[slot] = field.ctypes.data
                    # ABI stride slots follow the leaf's tensor inputs, excluding scalar coordinates.
                    strides[slot] = 2
                    self.assertEqual(call(0,1),0)
                    self.assertEqual(call(1,2),ATOMIC_LAYOUT_STATUS)
                    strides[slot] = 1
                    # When the output overlaps bias, row 1 observes the store from row 0.
                    shared = np.r_[bias, ft.type(0)]
                    inputs[names.index('bias')] = shared.ctypes.data
                    outputs[0] = shared[1:].ctypes.data
                    alias = shared.copy()
                    for row in range(6):
                        x = alias[row]
                        for at in range(offsets[row], offsets[row+1]):
                            v = field[keys[at]]
                            x += v*v-v
                        alias[row+1] = x
                    self.assertEqual(call(), 0)
                    np.testing.assert_array_equal(shared.view('u1'), alias.view('u1'))
                    inputs[names.index('bias')] = bias.ctypes.data
                    outputs[0] = out.ctypes.data
                    saved = offsets[-1]; offsets[-1] = len(keys)+1
                    try:
                        self.assertEqual(call(5,6),ATOMIC_BOUNDS_STATUS)
                    finally:
                        offsets[-1] = saved
