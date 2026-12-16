"""Read-only half captures can reuse their already converted private storage."""
from contextlib import ExitStack, nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, constant_table, input_tensor, load_block, store_block
from aks import conditional_captures
from aks.lowering import Lowerer


def nested(a: Buffer, out: Buffer, flag, count):
    saved = load_block(a, (0,), a.shape)
    state = constant_table((0.,)).broadcast_to(a.shape)
    if flag:
        for i in range(count):
            store_block(a, (0,), saved * 0)
            state = state * .5 + saved.cast('f32')
    else:
        for i in range(count):
            store_block(a, (0,), saved * 0)
            state = state * .25 - saved.cast('f32')
    store_block(out, (0,), state)


class CanonicalCaptureTests(unittest.TestCase):
    def test_only_converted_read_only_private_captures_are_forwarded(self):
        driver = object.__new__(Lowerer)
        driver.region_values = {}
        for dtype in ('f16', 'bf16'):
            source = input_tensor('source', (17, 19), dtype)
            saved = input_tensor('capture_0', source.shape, dtype)
            parameter = input_tensor('capture_1', (323,), dtype)
            driver.materialized = {source: (0, dtype), saved: (1024, 'f32')}
            driver._canonical_capture_storage = {}
            self.assertFalse(driver.reuse_capture(parameter, saved.reshape(323), scalar=True))
            conditional_captures.remember_conversion(driver, source, saved)
            self.assertTrue(driver.reuse_capture(parameter, saved.reshape(323), scalar=True))
            self.assertEqual(driver.materialized[parameter], (1024, 'f32'))
            self.assertFalse(driver.reuse_capture(parameter, saved.T))
            state = input_tensor('state_0', source.shape, dtype)
            driver.materialized[state] = (4096, 'f32')
            conditional_captures.remember_conversion(driver, source, state)
            self.assertNotIn((4096, 'f32'), driver._canonical_capture_storage)
            raw = input_tensor('raw', source.shape, dtype)
            another = input_tensor('capture_2', source.shape, dtype)
            driver.materialized[another] = (8192, 'f32')
            conditional_captures.remember_conversion(driver, raw, another)
            self.assertNotIn((8192, 'f32'), driver._canonical_capture_storage)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native worker')
class NativeCanonicalCaptureTests(unittest.TestCase):
    def test_all_half_encodings_branches_replay_and_snapshot_before_write(self):
        from aks import bfloat16_dtype, jit
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'canonical-captures')
        for backend in ('c', 'llvm'):
            for dtype in ('f2', bfloat16_dtype()):
                flag, count = np.array(False), np.array(0, 'i4')
                arrays = [(guarded_empty((65536,), dtype), guarded_empty((65536,), 'f4')) for _ in range(2)]
                with ExitStack() as life:
                    calls = []
                    for active, (a, out) in zip((False, True), arrays):
                        with nullcontext() if active else patch.object(conditional_captures, 'remember_conversion'):
                            entry = life.enter_context(jit(nested, compiler=compiler, backend=backend))
                            calls.append(life.enter_context(entry.prepare(a.array, out.array, flag, count)))
                    for selected in (False, True):
                        flag[...] = selected
                        for trips in (-1, 0, 1, 3):
                            count[...] = trips
                            for a, out in arrays:
                                a.array.view('u2')[...] = np.arange(65536, dtype='u2')
                                out.array.fill(-9)
                            for call in calls: call()
                            for old, new in zip(*arrays):
                                np.testing.assert_array_equal(old.array.view('u1'), new.array.view('u1'))
                            for pair in arrays:
                                for item in pair: item.check()


if __name__ == '__main__':
    unittest.main()
