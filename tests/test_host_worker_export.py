import ctypes
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from aks import Target, jit, program_id


def grid_values(x):
    values = x + program_id(0) * 13 + program_id(1)
    return values, values.sum(0)


@unittest.skipUnless(os.environ.get("AKS_NATIVE_TESTS") == "1", "requires native toolchain")
class HostWorkerExport(unittest.TestCase):
    def test_multiple_output_pitches_without_pool(self):
        for backend in ("c", "llvm"):
            with self.subTest(backend=backend), TemporaryDirectory() as tmp:
                data = np.array([7, -2, 11], dtype=np.int32)
                with jit(grid_values, backend=backend, target=Target.host()) as kernel:
                    with patch("aks.pool.build_pool_library", side_effect=AssertionError("unexpected pool build")):
                        root = kernel[3, 5].export_worker(Path(tmp) / "operator", data)

                spec = json.loads((root / "worker.json").read_text())
                from aks.cpp import main
                target = Target.host().to_dict()
                build = Path(tmp) / "spec.json"
                build.write_text(json.dumps(dict(arguments=dict(x=dict(shape=[3], dtype="i32")),
                    grid=[3, 5], backend=backend, target=target)))
                cli = Path(tmp) / "cli-worker"
                with patch("aks.pool.build_pool_library", side_effect=AssertionError("unexpected pool build")):
                    self.assertEqual(main(["worker", __file__, "--entry", "grid_values",
                                           "--spec", str(build), "--output", str(cli)]), 0)
                for name in ("worker.so", "worker.json", "worker.h", "armkit_worker.f90"):
                    self.assertEqual((root / name).read_bytes(), (cli / name).read_bytes(), name)
                outputs = spec["outputs"]
                self.assertEqual([v["program_shape"] for v in outputs], [[3], []])
                self.assertEqual([v["program_stride_bytes"] for v in outputs], [12, 4])
                buffers = [np.zeros(v["shape"], dtype=np.int32) for v in outputs]
                lib = ctypes.CDLL(str(root / spec["library"]))
                pointer = ctypes.c_void_p
                pointers = ctypes.POINTER(pointer)
                worker = lib.armkit_run_worker
                worker.argtypes = [pointers, pointers, ctypes.POINTER(ctypes.c_int64), pointer,
                                   ctypes.c_uint32, ctypes.c_uint32]
                worker.restype = ctypes.c_int
                width = 4
                alignment = spec["workspace_alignment"]
                storage = np.empty(width * spec["workspace_bytes_per_worker"] + alignment, dtype=np.uint8)
                workspace = storage.ctypes.data + (-storage.ctypes.data % alignment)
                inputs = (pointer * 1)(data.ctypes.data)
                destinations = (pointer * len(buffers))(*(a.ctypes.data for a in buffers))
                strides = (ctypes.c_int64 * 2)(1, 1)
                for lane in range(width):
                    self.assertEqual(worker(inputs, destinations, strides, workspace, lane, width), 0)
                expected = data + (13 * np.arange(3)[:, None] + np.arange(5))[:, :, None]
                np.testing.assert_array_equal(buffers[0], expected)
                np.testing.assert_array_equal(buffers[1], expected.sum(2))
