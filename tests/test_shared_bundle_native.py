"""Scheduled shared-stage AOT deployment tests, without timing old kernels."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing as npt

from aks import Kernel, OperatorBundle, Schedule, export_bundle, input_tensor
from aks.pool import NativePool
from aks.runtime import Compiler
from test_preparation import matrix


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class SharedBundleNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'shared-bundle'
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.compiler = Compiler(cache_dir=cls.root / 'cache')
        cls.pool = NativePool(4, compiler=cls.compiler)
        cls.records = []
        cls.attempts = 0

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.temp.cleanup()

    def case(self, dtype, axis, backend, *, scaled=False, shape=(33, 65, 19), sve=False):
        if sve:
            x = input_tensor('x', (33, 17))
            graph = Kernel('sve_bundle', (x.cumsum(1) * .5).cumsum(1))
        else:
            graph = matrix(dtype, shape=shape, block=(16, 16, 7) if scaled else None, epilogue=scaled)
        schedule = Schedule(matrix_engine='sve' if sve else 'sme', threads=4, task_rows=16,
            task_axis=axis, shared_packing=True, output_layout='strided', workspace_reuse=True,
            tile=(1, 16, 1) if sve else (16, 32, 32),
            bf16_mode='sme-standard' if dtype == 'bf16' else 'strict',
            task_policy=('static', 'dynamic')[axis])
        directory = self.root / ('case-' + str(type(self).attempts))
        type(self).attempts += 1
        directory.mkdir()
        executable = self.compiler.build(graph, backend=backend, schedule=schedule, pool=self.pool)
        path = export_bundle(executable, directory / 'export')
        path = path.rename(directory / 'relocated')
        rng = np.random.default_rng(591)
        arrays = {}
        for node in graph.inputs:
            data = rng.integers(-3, 4, size=node.shape).astype(node.dtype.numpy_name)
            if node.attr('name') in ('sa', 'sb'): data = (data * .125 + .5).astype('f4')
            arrays[node.attr('name')] = data[..., ::-1]
        node = graph.outputs[0]
        backing = np.full((node.shape[0], node.shape[1]*2), 83, dtype=node.dtype.numpy_name)
        output = backing[:, ::-2]
        raw = np.full(executable.workspace_bytes + 128, 0xA5, np.uint8)
        workspace = raw[64:-64]
        hidden = self.compiler.cache.with_name('cache-unavailable')
        self.compiler.cache.rename(hidden)
        try:
            with patch('aks.runtime.Toolchain.discover', side_effect=AssertionError('compiler discovery forbidden')), \
                 patch('subprocess.run', side_effect=AssertionError('subprocess forbidden during deployment')):
                bundle = OperatorBundle(path)
                with bundle.create_pool(cpus=self.pool.cpus) as pool:
                    self.assertIsNone(pool.compiler)
                    loaded = bundle.load(pool=pool)
                    self.assertEqual({k: v for k, v in loaded.metadata.items() if k != 'children'},
                                     {k: v for k, v in executable.metadata.items() if k != 'children'})
                    self.assertEqual([c.metadata for c in loaded.artifact_children],
                                     [c.metadata for c in executable.artifact_children])
                    call = loaded.prepare_launch(**arrays, outputs=(output,), workspace=workspace)
                    for _ in range(3):
                        arrays[next(iter(arrays))][...] *= -1
                        expected = graph.interpret(**arrays)[0]
                        workspace.fill(0xCD)
                        output.fill(83)
                        call()
                        npt.assert_allclose(output.astype('f4'), expected.astype('f4'), rtol=2e-5, atol=2e-5)
                        npt.assert_array_equal(backing[:, ::2], 83)
                        npt.assert_array_equal(raw[:64], 0xA5)
                        npt.assert_array_equal(raw[-64:], 0xA5)
                    for option in ('buffer_checks', 'dispatch'):
                        with self.assertRaisesRegex(ValueError, 'compiler'):
                            loaded.prepare_launch(**arrays, **{option: 'native'})
                    with call._guard._claim():
                        with self.assertRaises(RuntimeError): call()
                    workspace.flags.writeable = False
                    with self.assertRaises(ValueError): call()
                    workspace.flags.writeable = True
                    second = export_bundle(loaded, directory / 'reexport')
                    self.assertEqual(OperatorBundle(second).manifest, bundle.manifest)
                with self.assertRaisesRegex(RuntimeError, 'closed'): call()
                with self.assertRaisesRegex(RuntimeError, 'closed'): bundle.load(pool=pool)
                manifest = path / 'manifest.json'
                original = manifest.read_bytes()
                damaged = bundle.manifest
                damaged['workspace_offsets'][0] += 64
                manifest.write_text(json.dumps(damaged))
                try:
                    with patch('ctypes.CDLL', side_effect=AssertionError('invalid package was loaded')):
                        with self.assertRaises(ValueError): OperatorBundle(path)
                finally:
                    manifest.write_bytes(original)
        finally:
            hidden.rename(self.compiler.cache)
        self.records.append(dict(dtype=dtype, axis=axis, backend=backend, scaled=scaled,
            shape=list(shape), sve=sve, kernel=graph.to_dict(), schedule=schedule.to_dict(),
            bundle=str(path.relative_to(self.root)), reexport=str(second.relative_to(self.root)),
            replays=3, cache_hidden=True, compiler_blocked=True, pool_compiler_absent=True,
            guards_checked=True, closed_pool_rejected=True, corruption_rejected=True))
        (self.root / 'cases.json').write_text(json.dumps(self.records, indent=2))

    def test_types_axes_and_backends(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for axis in (0, 1):
                for backend in ('c', 'llvm'):
                    with self.subTest(dtype=dtype, axis=axis, backend=backend):
                        self.case(dtype, axis, backend)

    def test_scales_empty_and_sve(self):
        for backend in ('c', 'llvm'):
            for axis in (0, 1): self.case('i8', axis, backend, scaled=True)
            for shape in ((0, 9, 7), (7, 0, 9), (7, 9, 0)):
                self.case('i8', 0, backend, shape=shape)
            self.case('f32', 0, backend, sve=True)
