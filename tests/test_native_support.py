import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import NativeSupport, export_native_support
from aks.native_support import _sources
from aks.runtime import file_hash


class NativeSupportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.directory = self.root / 'support'
        self.directory.mkdir()
        self.compatibility = dict(system='Linux', machine='aarch64', pointer_bits=64, byteorder='little',
            implementation='CPython', python='test-python', numpy='test-numpy', soabi='test', suffix='.test.so')
        self.library = self.directory / '_aks_buffer_guard.test.so'
        header = bytearray(64)
        header[:7] = b'\x7fELF\x02\x01\x01'
        struct.pack_into('<HH', header, 16, 3, 183)
        self.library.write_bytes(header)
        (self.directory / 'pool.so').write_bytes(header)
        self.data = dict(format='aks-native-support', version=1, compatibility=self.compatibility,
            sources=_sources(), library=self.library.name, pool='pool.so',
            files={self.library.name: file_hash(self.library), 'pool.so': file_hash(self.library)})
        self.write()
        self.addCleanup(patch.stopall)
        patch('aks.buffer_guard.platform.system', return_value='Linux').start()
        patch('aks.buffer_guard.platform.python_implementation', return_value='CPython').start()
        patch('aks.native_support._compatibility', return_value=self.compatibility).start()

    def write(self):
        (self.directory / 'native-support.json').write_text(json.dumps(self.data), encoding='utf-8')

    def test_inspection_relocation_and_manifest_copy(self):
        with patch('importlib.util.module_from_spec', side_effect=AssertionError('inspection loaded code')):
            support = NativeSupport(self.directory)
            support.manifest['version'] = 5
            self.assertEqual(support.manifest['version'], 1)
            destination = self.root / 'moved'
            self.directory.rename(destination)
            self.assertEqual(NativeSupport(destination).manifest['files'], self.data['files'])

    def test_corruption_and_changed_manifest(self):
        support = NativeSupport(self.directory)
        self.library.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'hash'): support._load_module()
        self.data['version'] = 2
        self.write()
        with self.assertRaisesRegex(ValueError, 'manifest changed'): support._load_module()

    def test_compatibility_rejected_before_import(self):
        for field in ('python', 'numpy', 'soabi', 'implementation', 'suffix', 'machine', 'pointer_bits'):
            with self.subTest(field=field), patch('aks.native_support._compatibility',
                    return_value=dict(self.compatibility, **{field: 'different'})), \
                    patch('importlib.util.module_from_spec', side_effect=AssertionError('loaded incompatible code')):
                with self.assertRaisesRegex(ValueError, 'compatibility'): NativeSupport(self.directory)._load_module()

    def test_source_abi_mismatch(self):
        self.data['sources']['native/graph.h'] = '0' * 64
        self.write()
        with self.assertRaisesRegex(ValueError, 'source/ABI'): NativeSupport(self.directory)._load_module()

    def test_bad_paths_and_file_sets(self):
        for name in ('../evil.so', '/evil.so', 'D:evil.so', 'a\\evil.so'):
            with self.subTest(name=name):
                self.data['library'] = name
                self.data['files'] = {name: '0' * 64}
                self.write()
                with self.assertRaises(ValueError): NativeSupport(self.directory)
        self.data['library'] = self.library.name
        self.data['files'] = {self.library.name: file_hash(self.library), 'extra': '0' * 64}
        self.write()
        with self.assertRaisesRegex(ValueError, 'file set'): NativeSupport(self.directory)

    def test_symlink_rejected(self):
        # Mock the filesystem predicate so this check also runs without Windows symlink privileges.
        with patch.object(Path, 'is_symlink', return_value=True):
            with self.assertRaisesRegex(ValueError, 'regular local'): NativeSupport(self.directory)

    def test_duplicate_json_and_invalid_version(self):
        path = self.directory / 'native-support.json'
        path.write_text('{"version":1,"version":1}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'duplicate'): NativeSupport(self.directory)
        self.data['version'] = True
        self.write()
        with self.assertRaisesRegex(ValueError, 'manifest'): NativeSupport(self.directory)

    def test_wrong_elf_platform(self):
        header = bytearray(self.library.read_bytes())
        struct.pack_into('<H', header, 18, 62)
        self.library.write_bytes(header)
        self.data['files'][self.library.name] = file_hash(self.library)
        self.write()
        with self.assertRaisesRegex(ValueError, 'ELF platform'): NativeSupport(self.directory)

    def test_pool_corruption_rejected_before_import(self):
        support = NativeSupport(self.directory)
        (self.directory / 'pool.so').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'hash'): support.create_pool()

    def test_cached_load_still_validates_no_build(self):
        from aks import buffer_guard
        support = NativeSupport(self.directory)
        key = ('aot-native-support', str(support.directory), support._manifest_hash)
        module = object()
        with patch.dict(buffer_guard._modules, {key: module}), \
                patch('subprocess.run', side_effect=AssertionError('compiler invoked')):
            self.assertIs(buffer_guard._load_module(support), module)
            self.library.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'hash'): buffer_guard._load_module(support)

    def test_export_preserves_existing_directory(self):
        before = (self.directory / 'native-support.json').read_bytes()
        with patch('aks.buffer_guard._load_module', side_effect=AssertionError('unnecessary build')):
            with self.assertRaises(FileExistsError): export_native_support(self.directory, compiler=object())
        self.assertEqual((self.directory / 'native-support.json').read_bytes(), before)

    def test_export_copies_verified_artifact(self):
        sources = _sources()
        artifact = dict(library_sha256=file_hash(self.library), metadata=dict(
            source=sources['native/buffer_guard.cpp'], header=sources['native/pool.h'],
            graph_header=sources['native/graph.h'], **{k: self.compatibility[k]
                for k in ('python', 'soabi', 'numpy', 'suffix')}))
        (self.directory / 'artifact.json').write_text(json.dumps(artifact), encoding='utf-8')
        pool_directory = self.root / 'pool-cache'
        pool_directory.mkdir()
        pool = pool_directory / 'pool.so'
        pool.write_bytes(self.library.read_bytes())
        pool_artifact = dict(library_sha256=file_hash(pool), metadata=dict(abi=1,
            source_sha256=sources['native/omp_execution.cpp'], header_sha256=sources['native/pool.h'],
            grid_slots_header_sha256=sources['native/grid_slots.h'],
            graph_sequence_header_sha256=sources['native/graph_sequence.h'],
            grid_program_sha256=sources['native/grid_program.h'],
            grid_contract_sha256=sources['native/grid_contract.h'],
            graph_header_sha256=sources['native/graph.h'],
            loop_header_sha256=sources['native/loop.h'],
            loop_program_sha256=sources['native/loop_program.h']))
        (pool_directory / 'artifact.json').write_text(json.dumps(pool_artifact), encoding='utf-8')
        destination = self.root / 'export'
        with patch('aks.buffer_guard._load_module', return_value=SimpleNamespace(__file__=str(self.library))), \
                patch('aks.pool.build_pool_library', return_value=pool):
            self.assertEqual(export_native_support(destination, compiler=object()), destination)
        self.assertEqual(NativeSupport(destination).manifest['files'], self.data['files'])
        self.assertEqual((destination / self.library.name).read_bytes(), self.library.read_bytes())

    def test_pool_provider_does_not_fake_compiler(self):
        from aks.pool import NativePool
        pool = NativePool.__new__(NativePool)
        pool.compiler = object()
        self.assertIs(pool.binding_context, pool.compiler)
        pool._native_support = NativeSupport(self.directory)
        pool.compiler = None
        self.assertIs(pool.binding_context, pool._native_support)
        self.assertIsNone(pool.compiler)


if __name__ == '__main__':
    unittest.main()
