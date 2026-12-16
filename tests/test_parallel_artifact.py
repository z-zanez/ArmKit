"""Unloaded independent and shared-preparation task plans."""
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, OperatorBundle, Schedule, Target, input_tensor
from aks.parallel import ParallelArtifact
from aks.pool import NativePool
from aks.runtime import Compiler, Toolchain, file_hash
from test_preparation import TARGET, matrix


def fixture(mode, target=TARGET):
    if mode in ('shared', 'empty'):
        graph = matrix('f32', shape=(0 if mode == 'empty' else 33, 35, 19))
        lanes = target.sme_bits // 32
        schedule = Schedule(threads=2, matrix_engine='sme', tile=(lanes, 2 * lanes, 32),
                            task_rows=16, output_layout='strided', shared_packing=True)
    else:
        dtype = 'f64' if mode == 'scalar' else 'f32'
        graph = Kernel('parallel_affine', input_tensor('x', (35, 19), dtype) * 2 + 1)
        schedule = Schedule(threads=2, task_rows=8, output_layout='strided')
        if mode == 'sve':
            schedule = replace(schedule, matrix_engine='sve', tile=(1, target.sve_bits // 32, 1))
    return graph, schedule


class ParallelArtifactTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.compiler = Compiler.__new__(Compiler)
        self.compiler.identity = dict(triple='aarch64-linux-gnu', version='BiSheng LLVM 17.0.6',
                                      compiler='/unavailable/clang')
        self.header = bytearray(64)
        self.header[:7] = b'\x7fELF\x02\x01\x01'
        struct.pack_into('<HH', self.header, 16, 3, 183)
        self.pool = self.root / 'pool.so'
        self.pool.write_bytes(self.header)
        self.builds = []

    def build(self, source, backend, metadata):
        key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        directory = self.root / key
        directory.mkdir(exist_ok=True)
        library = directory / 'kernel.so'
        library.write_bytes(self.header + key.encode())
        library.with_suffix('.c' if backend == 'c' else '.ll').write_text(source, encoding='utf-8', newline='\n')
        self.builds.append(key)
        return library, dict(metadata=metadata, library_sha256=file_hash(library))

    def compile(self, mode='scalar', backend='llvm'):
        graph, schedule = fixture(mode)
        with patch.object(self.compiler, '_build_artifact', side_effect=self.build), \
             patch('aks.pool.build_pool_library', return_value=self.pool), \
             patch.object(NativePool, '__init__', side_effect=AssertionError('created workers')), \
             patch.object(Target, 'host', side_effect=AssertionError('probed host')), \
             patch('ctypes.CDLL', side_effect=AssertionError('loaded library')):
            return self.compiler.compile(graph, schedule=schedule, backend=backend, target=TARGET)

    def test_both_backends_export_all_plan_kinds_without_runtime(self):
        for backend in ('llvm', 'c'):
            for mode in ('scalar', 'sve', 'shared', 'empty'):
                with self.subTest(backend=backend, mode=mode):
                    artifact = self.compile(mode, backend)
                    self.assertIs(type(artifact), ParallelArtifact)
                    self.assertFalse(callable(artifact))
                    with patch('ctypes.CDLL', side_effect=AssertionError('loaded at export')):
                        path = artifact.export(self.root / (mode + backend))
                        bundle = OperatorBundle(path)
                    self.assertEqual(bundle.manifest['kind'], 'parallel')
                    self.assertEqual(bundle.manifest['workspace_bytes'], artifact.workspace_bytes)
                    self.assertEqual(bundle.manifest['workspace_offsets'], list(artifact.workspace_offsets))
                    self.assertEqual(bundle.manifest['version'], 2 if artifact._shared else 1)
                    if mode == 'shared':
                        self.assertTrue(artifact._shared[1])
                        with self.assertRaisesRegex(TypeError, 'complete parallel plan'):
                            artifact._shared[1][0].export(self.root / 'partial')

    def test_reuses_equal_tasks_and_owns_metadata(self):
        artifact = self.compile()
        self.assertLess(len(self.builds), len(artifact.children))
        self.assertEqual(len(set(self.builds)), len(self.builds))
        with self.assertRaises(FrozenInstanceError):
            artifact.pool_sha256 = 'changed'
        artifact.children[0].metadata['metadata']['workspace_bytes'] = 999
        self.assertNotEqual(artifact.children[0].workspace_bytes, 999)

    def test_only_fp64_shared_tasks_query_segment_cache(self):
        from aks.shared_launch import lower_shared
        target = replace(TARGET, features=(*TARGET.features, 'sme-f64f64', 'sme-fa64'))
        for dtype in ('f32', 'f16', 'bf16', 'i8', 'f64'):
            graph = matrix(dtype, shape=(33, 35, 19))
            _, schedule = fixture('shared')
            if dtype == 'bf16':
                schedule = replace(schedule, bf16_mode='sme-standard')
            with patch('aks.cache_locality.private_l2_bytes', return_value=None) as cache:
                lower_shared(graph, schedule, target)
            self.assertEqual(cache.call_count, int(dtype == 'f64'))
        graph = matrix('f64', shape=(33, 35, 19))
        with patch('aks.cache_locality.private_l2_bytes', side_effect=AssertionError('historical probe')):
            lower_shared(graph, schedule, target, legacy_fp64_segments=True)

    def test_changed_pool_and_invalid_workspace_plan_are_rejected(self):
        artifact = self.compile()
        self.pool.write_bytes(self.header + b'changed')
        with self.assertRaisesRegex(ValueError, 'pool library differs'):
            artifact.export(self.root / 'changed')
        self.assertFalse((self.root / 'changed').exists())
        self.pool.write_bytes(self.header)
        broken = replace(artifact, children=artifact.children[:-1])
        with self.assertRaises(ValueError):
            broken.export(self.root / 'invalid')
        self.assertFalse((self.root / 'invalid').exists())

    def test_mismatched_pool_architecture_is_rejected_without_loading(self):
        wrong = self.header.copy()
        struct.pack_into('<H', wrong, 18, 62)
        self.pool.write_bytes(wrong)
        with self.assertRaisesRegex(ValueError, 'different platforms'):
            self.compile()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeParallelArtifactTests(unittest.TestCase):
    def test_parallel_export_relocation_cache_and_fresh_consumers(self):
        target = Target.host()
        target.require('sve', 'sme', 'sve2', 'sme-f32f32')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'unloaded-parallel'
            root.mkdir(parents=True)
            compiler = Compiler(cache_dir=root / 'cache')
            records = []
            for backend in ('llvm', 'c'):
                for mode in ('scalar', 'sve', 'shared', 'empty'):
                    with self.subTest(backend=backend, mode=mode):
                        graph, schedule = fixture(mode, target)
                        with patch('ctypes.CDLL', side_effect=AssertionError('loaded on build host')), \
                             patch.object(NativePool, '__init__', side_effect=AssertionError('created workers')), \
                             patch.object(Target, 'host', side_effect=AssertionError('probed build host')):
                            artifact = compiler.compile(graph, backend=backend, schedule=schedule, target=target)
                            path = artifact.export(root / (mode + '-' + backend))
                            with patch('subprocess.run', side_effect=AssertionError('cache missed')):
                                cached = compiler.compile(graph, backend=backend, schedule=schedule, target=target)
                            self.assertEqual(artifact.pool_sha256, cached.pool_sha256)
                            self.assertEqual([c.metadata for c in artifact.artifact_children],
                                             [c.metadata for c in cached.artifact_children])
                        moved = path.rename(path.with_name(path.name + '-relocated'))
                        with NativePool(2, compiler=compiler) as pool:
                            ordinary = compiler.build(graph, backend=backend, schedule=schedule, target=target, pool=pool)
                            self.assertEqual(ordinary.workspace_bytes, artifact.workspace_bytes)
                            self.assertEqual(ordinary.workspace_offsets, artifact.workspace_offsets)
                            self.assertEqual([c.metadata for c in ordinary.artifact_children],
                                             [c.metadata for c in artifact.artifact_children])
                        env = dict(os.environ, PATH='/aks-no-compiler', PYTHONPATH='', PYTHONHOME='')
                        consumer = subprocess.run([sys.executable, '-I', '-B',
                            str(Path(__file__).with_name('parallel_artifact_consumer.py')), str(moved), mode],
                            env=env, capture_output=True, text=True, timeout=90)
                        (root / (mode + '-' + backend + '-consumer.log')).write_text(consumer.stdout + consumer.stderr)
                        self.assertEqual(consumer.returncode, 0, consumer.stdout + consumer.stderr)
                        self.assertIn('PARALLEL_ARTIFACT_COMPILER_FREE_PASS ' + mode, consumer.stdout)
                        records.append(dict(backend=backend, mode=mode, export=moved.name,
                            workspace_bytes=artifact.workspace_bytes, cache_reused=True,
                            equivalent_to_build=True, fresh_consumer=True))
            (root / 'results.json').write_text(json.dumps(dict(cases=records, target=target.to_dict(),
                performance_retimed=False, foreign_host_accepted=False), indent=2) + '\n')


if __name__ == '__main__':
    unittest.main()
