import os
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, Target, arange, for_loop, gather, input_tensor
from aks.private_contiguous import bounded_origin


class Evaluator:
    reference_ranges = {}
    def const(self, body, value): return value
    def emit(self, body, op, dtype, condition, *values):
        if op == 'arm_any':
            return condition
        assert op == 'select'
        a, b = values
        return a if condition else b


def graph(dtype='f32', height=5, width=17, offset=1, masked=True):
    x = input_tensor('x', (height, width), dtype)
    capture = (input_tensor('offset', (), 'i32'),) if offset is None else ()
    def body(iteration, state, *parameters):
        shift = parameters[0] if parameters else offset
        rows, cols = arange(height).reshape(height, 1), arange(width)
        indices = (rows+shift)*width+cols
        return gather(state.reshape(height*width), indices,
                      mask=(cols%3).ne(1) if masked else True, other=-2)
    return Kernel('bounded_private_reads', for_loop(3, x, body, captures=capture))


class PrivateBoundsTests(unittest.TestCase):
    def test_inactive_pointer_bases_and_tail_equivalence(self):
        for lanes in (4, 8, 16, 32, 64):
            for extent in (17, 33, 85, 2**31-1):
                for begin in (0, extent-1, extent, 2**31-2*lanes-2):
                    if begin+2*lanes+1 >= 2**31:
                        continue
                    index = arange(2*lanes+1)+begin
                    for start in range(0, 4*lanes, lanes):
                        first = begin+start
                        valid = [start+lane < index.shape[0] and first+lane < extent
                                 for lane in range(lanes)]
                        base = bounded_origin(Evaluator(), index, first, any(valid), [])
                        self.assertIsNotNone(base)
                        self.assertTrue(0 <= base < extent)
                        for lane in range(lanes):
                            if valid[lane]:
                                self.assertEqual(base+lane, first+lane)
                                self.assertLess(base+lane, extent)

    def test_unknown_negative_and_wrapped_ranges_reject(self):
        for index in (arange(17)-1, arange(17)+2147483640,
                      arange(17)+input_tensor('offset', (), 'i32')):
            self.assertIsNone(bounded_origin(Evaluator(), index, 0, True, []))

    def test_rejected_paths_keep_preceding_lowering(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(1, 64, 1))
        for offset in (-1, None, 2**28):
            kernel = graph(offset=offset)
            current = lower_sve(kernel, schedule, target)
            with patch('aks.private_contiguous.bounded_origin', return_value=None):
                preceding = lower_sve(kernel, schedule, target)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(current), emitter().emit(preceding))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativePrivateBoundsTests(unittest.TestCase):
    def test_active_final_lane_reads_the_last_element(self):
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'active-tail')
        for dtype in ('f32', 'i32', 'f16', 'bf16'):
            storage = {'f32': 'f4', 'i32': 'i4', 'f16': 'f2', 'bf16': bfloat16_dtype()}[dtype]
            kernel = graph(dtype=dtype, masked=False)
            raw = np.arange(85).reshape(5, 17).astype(storage)
            expected = np.full((5, 17), -2, storage)
            expected[:2] = raw[3:]
            for backend in ('c', 'llvm'):
                exe = compiler.build(kernel, backend=backend)
                out = guarded_empty((5, 17), storage)
                scratch = guarded_empty((exe.workspace_bytes,), 'u1')
                call = exe.prepare(x=raw, outputs=(out.array,), workspace=scratch.array)
                for _ in range(2):
                    actual, = call()
                    np.testing.assert_array_equal(actual.view('u1'), expected.view('u1'))
                    out.check()
                    scratch.check()

    def test_masks_tails_empty_reads_and_state_rotation(self):
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'private-bounds')
        for dtype in ('f32', 'i32', 'f16', 'bf16'):
            storage = {'f32': 'f4', 'i32': 'i4', 'f16': 'f2', 'bf16': bfloat16_dtype()}[dtype]
            for offset in (0, 1, 5):
                kernel = graph(dtype=dtype, offset=offset)
                for backend in ('c', 'llvm'):
                    schedule = replace(Schedule(**compiler.plan(kernel, backend=backend)['schedule']),
                                       output_layout='strided')
                    choices = []
                    def trace(*args):
                        result = bounded_origin(*args)
                        choices.append(result is not None)
                        return result
                    with patch('aks.private_contiguous.bounded_origin', side_effect=trace):
                        current = compiler.build(kernel, backend=backend, schedule=schedule)
                    if offset < 5:
                        self.assertTrue(any(choices), (dtype, offset, backend))
                    with patch('aks.private_contiguous.bounded_origin', return_value=None):
                        preceding = compiler.build(kernel, backend=backend, schedule=schedule)
                    raw = np.arange(85).reshape(5, 17).astype(storage)
                    if dtype == 'f32':
                        raw[:, ::5] = -0.
                        raw[:, ::7] = np.nan
                    original = raw.copy()
                    out = guarded_empty((5, 34), storage)
                    out.array.fill(123)
                    scratch = guarded_empty((current.workspace_bytes,), 'u1')
                    call = current.prepare(x=raw[:, ::-1], outputs=(out.array[:, ::2],), workspace=scratch.array)
                    expected, = preceding(x=raw[:, ::-1])
                    for _ in range(2):
                        actual, = call()
                        np.testing.assert_array_equal(actual.copy().view('u1'), expected.copy().view('u1'))
                        out.check()
                        scratch.check()
                        np.testing.assert_array_equal(out.array[:, 1::2].astype('f4'), 123)
                    np.testing.assert_array_equal(raw.view('u1'), original.view('u1'))


if __name__ == '__main__':
    unittest.main()
