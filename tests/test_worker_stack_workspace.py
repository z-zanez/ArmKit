import ctypes
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from aks import Target, jit, program_id
from aks.worker_range import WorkerRange


def linear_updates(x, steps):
    a = x + program_id(0).cast('f64')
    b = x + 1.0
    for i in range(steps):
        factor = x + i.cast('f64')
        a = factor.fma(x, a)
        b = factor.fma(x + 1.0, b)
    return a, b


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires native toolchain')
class HostWorkerWorkspace(unittest.TestCase):
    def test_stack_and_external_scratch(self):
        p = ctypes.c_void_p
        for backend in ('c', 'llvm'):
            for width in (4, 256):
                with self.subTest(backend=backend, width=width), tempfile.TemporaryDirectory() as temp:
                    x = np.arange(width, dtype='f8')
                    with jit(linear_updates, backend=backend, target=Target.host()) as op:
                        artifact = op[2].compile_artifact(x, 3)
                        plan = WorkerRange.from_grid(artifact)
                        old_core = SimpleNamespace(workspace_bytes=artifact.core.workspace_bytes,
                                                   executable=SimpleNamespace(metadata={'metadata': {}}))
                        legacy = WorkerRange.from_grid(SimpleNamespace(
                            grid=artifact.grid, kernel=artifact.kernel, core=old_core))
                        self.assertEqual(legacy.stack_bytes, 0)
                        self.assertGreater(legacy.scratch_stride, 0)
                        package = artifact.export_worker(Path(temp) / 'operator')
                    spec = json.loads((package / 'worker.json').read_text())
                    stride = spec['workspace_bytes_per_worker']
                    self.assertEqual(stride, plan.scratch_stride)
                    self.assertEqual(stride == 0, width == 4)
                    if width == 256:
                        self.assertGreater(stride, 1024)
                    worker = ctypes.CDLL(str(package / spec['library'])).armkit_run_worker
                    worker.argtypes = [ctypes.POINTER(p), ctypes.POINTER(p),
                                       ctypes.POINTER(ctypes.c_int64), p, ctypes.c_uint32, ctypes.c_uint32]
                    worker.restype = ctypes.c_int
                    inputs = (p*1)(x.ctypes.data)
                    outs = [np.empty((2, width)) for _ in range(2)]
                    outputs = (p*2)(*(o.ctypes.data for o in outs))
                    strides = (ctypes.c_int64*3)(1, 1, 1)
                    buffer = np.empty(2*stride+64, 'u1')
                    scratch = (buffer.ctypes.data + 63) & ~63
                    for lane in (0, 1):
                        if stride:
                            self.assertEqual(worker(inputs, outputs, strides, None, lane, 2), -1)
                        self.assertEqual(worker(inputs, outputs, strides, scratch if stride else None, lane, 2), 0)
                        a, b = x + lane, x + 1.0
                        for i in range(3):
                            a += (x+i)*x
                            b += (x+i)*(x+1)
                        np.testing.assert_array_equal(outs[0][lane], a)
                        np.testing.assert_array_equal(outs[1][lane], b)
