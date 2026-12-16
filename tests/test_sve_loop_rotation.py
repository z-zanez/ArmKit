from dataclasses import replace
import os
from pathlib import Path
import unittest

import numpy as np
from aks import Kernel, Schedule, Target, arange, for_loop, input_tensor, while_loop
from aks.sve_loop_rotation import select_schedule


def graph(size, *, kind='counted', dtype='f32', trips=None, prefix=''):
    x = input_tensor(prefix + 'x', (size,), dtype)
    count = input_tensor(prefix + 'count', (), 'i32') if trips is None else trips
    index = arange(size)
    def step(value):
        neighbor = value.gather(index + 1, mask=index < size - 1, other=0)
        return value + neighbor if dtype == 'i32' else value * .5 + neighbor * .125
    if kind == 'pointwise':
        result = for_loop(count, x, lambda i, value: value + 1)
    elif kind == 'nested':
        result = for_loop(count, x, lambda i, value: for_loop(2, value, lambda j, inner: step(inner)))
    elif kind == 'while':
        result = while_loop(lambda value, left: left > 0, (x, count),
                            lambda value, left: (step(value), left - 1))
    else:
        result = for_loop(count, x, lambda i, value: step(value))
    return Kernel('rotation_' + kind, result)


class AutomaticRotationTests(unittest.TestCase):
    def test_size_inplace_trip_count_and_nested_regions(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        base = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        for size, expected in ((0, False), (1, False), (17, False), (127, False), (129, True), (1025, True)):
            for kind in ('counted', 'while', 'nested'):
                self.assertEqual(select_schedule(graph(size, kind=kind), base, target).state_rotation, expected)
        for trips in (0, 1):
            self.assertEqual(select_schedule(graph(1025, trips=trips), base, target), base)
        self.assertEqual(select_schedule(graph(1025, kind='pointwise'), base, target), base)
        scalar = replace(base, matrix_engine='scalar')
        self.assertEqual(select_schedule(graph(1025), scalar, target), scalar)
        mixed = Kernel('mixed', (*graph(1025).outputs, *graph(17, prefix='small_').outputs))
        self.assertEqual(select_schedule(mixed, base, target), base)
        explicit = replace(base, state_rotation=True)
        self.assertEqual(select_schedule(graph(1025), explicit, target), explicit)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm node')
class NativeAutomaticRotationTests(unittest.TestCase):
    def test_default_schedule_layout_guards_aliases_and_replay(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'automatic-rotation')
        for size, kind, dtype in ((129, 'counted', 'f32'), (257, 'while', 'f32'),
                                  (193, 'nested', 'f32'), (65, 'while', 'f64'), (129, 'counted', 'i32')):
            kernel = graph(size, kind=kind, dtype=dtype)
            for backend in ('c', 'llvm'):
                planned = Schedule(**compiler.plan(kernel, backend=backend)['schedule'])
                self.assertEqual(planned.state_rotation, planned.matrix_engine == 'sve',
                                 (size, kind, dtype, backend, planned))
                current = compiler.build(kernel, backend=backend, schedule=planned)
                self.assertEqual(current.metadata['metadata']['schedule'], planned.to_dict())
                previous = compiler.build(kernel, backend=backend, schedule=replace(planned, state_rotation=False))
                self.assertEqual(current.metadata['library_sha256'] == previous.metadata['library_sha256'],
                                 not planned.state_rotation)
                source = np.arange(size, dtype={'f32': 'f4', 'f64': 'f8', 'i32': 'i4'}[dtype]) % 7
                inputs = dict(x=source[::-1], count=np.array(0, 'i4'))
                for strided in (False, True):
                    exe = compiler.build(kernel, backend=backend,
                        schedule=replace(planned, output_layout='strided')) if strided else current
                    outputs = [guarded_empty((size * 2,) if strided and n.shape else n.shape, n.dtype.numpy_name)
                               for n in kernel.outputs]
                    for out in outputs:
                        out.array.fill(2345)
                    scratch = guarded_empty((exe.workspace_bytes,), 'u1')
                    call = exe.prepare(**inputs, outputs=tuple(o.array[::2] if strided and o.array.ndim else o.array
                        for o in outputs), workspace=scratch.array)
                    for iterations in (0, 1, 2, 5, 0):
                        inputs['count'][...] = iterations
                        expected = previous(**inputs)
                        original = inputs['x'].copy()
                        for a, b in zip(call(), expected):
                            np.testing.assert_array_equal(np.ascontiguousarray(a).reshape(-1).view('u1'),
                                                          np.ascontiguousarray(b).reshape(-1).view('u1'))
                        np.testing.assert_array_equal(inputs['x'], original)
                        scratch.check()
                        for out in outputs:
                            out.check()
                            if strided and out.array.ndim:
                                np.testing.assert_array_equal(out.array[1::2], 2345)
                    if dtype != 'i32':
                        source[::11] = np.nan
                        source[::13] = -0.
                        inputs['count'][...] = 3
                        for a, b in zip(call(), previous(**inputs)):
                            np.testing.assert_array_equal(a, b)
                    source[:] = np.arange(size) % 7

