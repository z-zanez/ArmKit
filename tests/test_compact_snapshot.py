"""Private snapshots preserve scalar capture conversions and old values."""
from contextlib import ExitStack, nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import bfloat16_dtype, jit
from aks.runtime import Compiler
from aks.testing import guarded_empty
from test_capture_views import snapshot_loop, snapshot_branch, masked_capture


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 compute job required')
class CompactSnapshotNativeTests(unittest.TestCase):
    def test_narrow_read_capture_payloads_and_old_values(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'compact-snapshot')
        bits = np.array([0,0x8000,1,0x8001,0x3f80,0x7f80,0xff80,
                         0x7fc1,0x7f81,0x7c00,0xfc00,0x7e01,0x7c01], 'u2')
        for backend in ('llvm','c'):
            for dtype in (np.dtype('f2'),bfloat16_dtype()):
                for function in (snapshot_loop,snapshot_branch,masked_capture):
                    with self.subTest(backend=backend,dtype=str(dtype),function=function.__name__):
                        with ExitStack() as stack:
                            calls, datasets = [], []
                            shape = (13,17)
                            output_shape = (17,19) if function is masked_capture else shape
                            control = np.array(True,'?') if function is snapshot_branch else np.array(2,'i4')
                            for compact in (False,True):
                                a,out = guarded_empty(shape,dtype),guarded_empty(output_shape,'f4')
                                a.array.fill(0)
                                entry = stack.enter_context(jit(function,compiler=compiler,backend=backend))
                                with nullcontext() if compact else patch('aks.compact_snapshot.reserve',return_value=False):
                                    call = stack.enter_context(entry.prepare(a.array,out.array,control))
                                calls.append(call); datasets.append((a,out))
                            self.assertLess(calls[1].compiled.workspace_bytes,calls[0].compiled.workspace_bytes)
                            for trips in (0,1,3):
                                control[...] = trips % 2 if function is snapshot_branch else trips
                                for call,(a,out) in zip(calls,datasets):
                                    a.array.view('u2')[...] = np.resize(bits,shape)
                                    out.array.fill(-9)
                                    call(); a.check(); out.check()
                                for before,after in zip(*datasets):
                                    np.testing.assert_array_equal(before.array.view('u1'),after.array.view('u1'))
