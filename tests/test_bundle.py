from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, OperatorBundle, Schedule, Target, export_bundle, input_tensor, load_bundle
from aks.bundle import _check_target, _elf
from aks.runtime import Executable, file_hash


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self):
        executable = Executable.__new__(Executable)
        executable._resolver = None
        executable.kernel = Kernel('fixture', input_tensor('x', (7,)) * 2)
        executable.library = self.root / 'kernel.so'
        header = bytearray(64)
        header[:7] = b'\x7fELF\x02\x01\x01'
        struct.pack_into('<HH', header, 16, 3, 183)
        executable.library.write_bytes(header)
        source = executable.library.with_suffix('.c')
        source.write_text('fixture', encoding='utf-8')
        metadata = {'abi': 2, 'backend': 'c', 'kernel': executable.kernel.to_dict(),
                    'schedule': Schedule().to_dict(), 'target': None, 'workspace_bytes': 0,
                    'source_sha256': file_hash(source)}
        executable.metadata = {'metadata': metadata, 'library_sha256': file_hash(executable.library)}
        executable.workspace_bytes = 0
        return executable

    def bundle(self):
        return export_bundle(self.fixture(), self.root / 'bundle')

    def rewrite(self, directory, change):
        path = directory / 'manifest.json'
        data = json.loads(path.read_text())
        change(data)
        path.write_text(json.dumps(data), encoding='utf-8')

    def test_export_inspect_is_nonexecuting_and_relocatable(self):
        with patch('ctypes.CDLL', side_effect=AssertionError('must not load native code')):
            directory = self.bundle()
            moved = self.root / 'relocated'
            directory.rename(moved)
            bundle = OperatorBundle(moved)
            self.assertEqual(bundle.kernel.digest, self.fixture().kernel.digest)
            data = bundle.manifest
            data['version'] = 999
            self.assertEqual(bundle.manifest['version'], 1)
            from aks.__main__ import main
            output = io.StringIO()
            with redirect_stdout(output): main(['inspect', str(moved)])
            self.assertEqual(json.loads(output.getvalue())['kind'], 'serial')

    def test_never_overwrite_destination(self):
        executable = self.fixture()
        directory = export_bundle(executable, self.root / 'bundle')
        original = (directory / 'manifest.json').read_bytes()
        with self.assertRaises(FileExistsError): export_bundle(executable, directory)
        self.assertEqual((directory / 'manifest.json').read_bytes(), original)

    def test_reject_changed_library_or_source_before_publish(self):
        for name in ('kernel.so', 'kernel.c'):
            executable = self.fixture()
            (self.root / name).write_bytes(b'changed')
            with self.assertRaises(ValueError): export_bundle(executable, self.root / 'failed')
            self.assertFalse((self.root / 'failed').exists())

    def test_reject_corruption_before_loading(self):
        directory = self.bundle()
        bundle = OperatorBundle(directory)
        library = next(iter(bundle.manifest['libraries'].values()))['library']
        (directory / library).write_bytes(b'corrupt')
        with patch('ctypes.CDLL', side_effect=AssertionError('must not load native code')):
            with self.assertRaisesRegex(ValueError, 'hash mismatch'): bundle.load()

    def test_reject_paths_and_symlinks(self):
        directory = self.bundle()
        data = (directory / 'manifest.json').read_text()
        for path in ('../kernel.so', '/tmp/kernel.so', 'C:/kernel.so', 'a\\b', 'a//b', './kernel.so'):
            with self.subTest(path=path):
                (directory / 'manifest.json').write_text(data)
                self.rewrite(directory, lambda d: d['files'].update({path: '0' * 64}))
                with self.assertRaises(ValueError): OperatorBundle(directory)
        (directory / 'manifest.json').write_text(data)
        link = self.root / 'linked'
        try: link.symlink_to(directory, target_is_directory=True)
        except OSError: return  # Windows may forbid creating symlinks.
        with self.assertRaisesRegex(ValueError, 'symlink'): OperatorBundle(link)

    def test_reject_format_metadata_and_workspace_changes(self):
        directory = self.bundle()
        original = (directory / 'manifest.json').read_text()
        changes = [lambda d: d.update(version=2), lambda d: d.update(version=True),
                   lambda d: d.update(kernel_abi=1), lambda d: d.update(workspace_bytes=3),
                   lambda d: d.update(children=[]), lambda d: d['kernel'].update(name='wrong'),
                   lambda d: next(iter(d['libraries'].values()))['artifact']['metadata'].update(abi=1)]
        for change in changes:
            (directory / 'manifest.json').write_text(original)
            self.rewrite(directory, change)
            with self.assertRaises(ValueError): OperatorBundle(directory)
        (directory / 'manifest.json').write_text('{"version":1,"version":1}')
        with self.assertRaisesRegex(ValueError, 'duplicate'): OperatorBundle(directory)

    def test_platform_and_feature_contracts(self):
        bundle = OperatorBundle(self.bundle())
        with patch('platform.system', return_value='Linux'), patch('platform.machine', return_value='x86_64'):
            with self.assertRaisesRegex(ValueError, 'architecture'): bundle.load()
        metadata = {'target': {'features': ['sve'], 'sve_bits': 512}}
        with self.assertRaises(ValueError): _check_target(metadata, Target('aarch64-linux'))
        with self.assertRaisesRegex(ValueError, 'sve_bits'):
            _check_target(metadata, Target('aarch64-linux', features=('sve',), sve_bits=256))
        _check_target(metadata, Target('aarch64-linux', features=('sve',), sve_bits=512))
        with self.assertRaises(ValueError): bundle.create_pool()

    def test_non_library_elf_rejected(self):
        executable = self.fixture()
        value = bytearray(executable.library.read_bytes())
        for offset, byte in ((4, 1), (5, 2), (16, 2), (18, 0)):
            changed = value.copy()
            changed[offset] = byte
            executable.library.write_bytes(changed)
            with self.assertRaises(ValueError): _elf(executable.library)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires allocated native compiler environment')
class NativeBundleTests(unittest.TestCase):
    def setUp(self):
        from aks.runtime import Compiler
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.compiler = Compiler(cache_dir=self.root / 'cache')

    def check(self, kernel, arrays, schedule):
        from aks.pool import NativePool
        for backend in ('llvm', 'c'):
            path = self.root / (kernel.name + backend)
            if schedule.threads > 1:
                with NativePool(schedule.threads, compiler=self.compiler) as pool:
                    executable = self.compiler.build(kernel, backend=backend, schedule=schedule, pool=pool)
                    export_bundle(executable, path)
            else:
                export_bundle(self.compiler.build(kernel, backend=backend, schedule=schedule), path)
            path = path.rename(path.with_name(path.name + '-moved'))
            bundle = OperatorBundle(path)
            hidden = self.compiler.cache.with_name('cache-unavailable')
            self.compiler.cache.rename(hidden)
            self.addCleanup(lambda: hidden.rename(self.compiler.cache) if hidden.exists() else None)
            with patch('aks.runtime.Toolchain.discover', side_effect=AssertionError('compiler discovery forbidden')), \
                 patch('subprocess.run', side_effect=AssertionError('subprocess forbidden during load')):
                if schedule.threads > 1:
                    with bundle.create_pool() as pool:
                        self.assertIsNone(pool.compiler)
                        compiled = bundle.load(pool=pool)
                        for option in ('buffer_checks', 'dispatch'):
                            with self.assertRaisesRegex(ValueError, 'compiler'):
                                compiled.prepare_launch(**arrays, **{option: 'native'})
                        actual = compiled.prepare_launch(**arrays)()
                        self.assertEqual(len(set(bundle.manifest['children'])), len(bundle.manifest['libraries']))
                else:
                    compiled = load_bundle(path)
                    actual = compiled(**arrays)
            hidden.rename(self.compiler.cache)
            for got, ref in zip(actual, kernel.interpret(**arrays)):
                np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
            if schedule.threads > 1:
                with self.assertRaisesRegex(RuntimeError, 'closed'): compiled(**arrays)
            else:
                with self.assertRaises(ValueError): compiled(**{**arrays, 'unknown': np.ones(1)})
        return bundle

    def test_serial_scalar_strides_and_multi_output(self):
        x = input_tensor('x', (11, 7))
        self.check(Kernel('serial', (x * 2 + 1, x.sum(1))),
                   {'x': np.arange(77, dtype=np.float32).reshape(11, 7)[:, ::-1]}, Schedule())

    def test_parallel_strided_plan_and_corruption(self):
        x = input_tensor('x', (7, 23))
        y = x[:, 1::2].T
        bundle = self.check(Kernel('parallel', y / (y.abs().max(1, True) + 1)),
            {'x': np.arange(161, dtype=np.float32).reshape(7, 23)[:, ::-1]},
            Schedule(threads=2, task_rows=3, task_policy='static'))
        path = bundle.directory / 'manifest.json'
        data = bundle.manifest
        data['plan']['tasks'][0]['stop'] += 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'parallel plan'): OperatorBundle(bundle.directory)

    def test_empty_parallel_operator(self):
        x = input_tensor('x', (0, 7))
        self.check(Kernel('empty', x + 1), {'x': np.empty((0, 7), np.float32)}, Schedule(threads=2))

    def test_standalone_c_and_cpp_after_cache_unavailable(self):
        x = input_tensor('x', (7,))
        kernel = Kernel('standalone', x * 2 + 1)
        for backend in ('llvm', 'c'):
            path = export_bundle(self.compiler.build(kernel, backend=backend), self.root / backend)
            bundle = OperatorBundle(path)
            library = path / next(iter(bundle.manifest['libraries'].values()))['library']
            for language in ('c', 'c++'):
                application = self.root / (backend + ('-c' if language == 'c' else '-cpp'))
                command = [self.compiler.identity['compiler'], *self.compiler.toolchain.flags, '-x', language,
                           str(Path(__file__).with_name('bundle_probe.c')), '-I', str(path / 'include'),
                           '-ldl', '-o', str(application)]
                subprocess.run(command, check=True, capture_output=True, text=True)
                env = {**os.environ, 'PYTHONPATH': '', 'AKS_CC': '/missing-compiler', 'AKS_CACHE_DIR': '/missing-cache'}
                hidden = self.compiler.cache.with_name('cache-unavailable')
                self.compiler.cache.rename(hidden)
                try:
                    result = subprocess.run([str(application), str(library)], env=env, check=True, capture_output=True, text=True)
                finally:
                    hidden.rename(self.compiler.cache)
                self.assertIn('AOT_NATIVE_PASS', result.stdout)

    def test_build_cli(self):
        from aks.__main__ import main
        x = input_tensor('x', ('N',))
        source = self.root / 'input.json'
        source.write_text(Kernel('cli_bundle', x + 2).to_json())
        for threads in (1, 2):
            destination = self.root / ('cli-' + str(threads))
            with patch.dict(os.environ, {'AKS_CACHE_DIR': str(self.compiler.cache)}), redirect_stdout(io.StringIO()):
                main(['build', str(source), '--bindings', '{"N":7}', '--schedule', json.dumps({'threads': threads}),
                      '--output', str(destination)])
            bundle = OperatorBundle(destination)
            if threads == 1:
                np.testing.assert_array_equal(bundle.load()(x=np.ones(7, np.float32))[0], np.full(7, 3, np.float32))
            else:
                with bundle.create_pool() as pool:
                    np.testing.assert_array_equal(bundle.load(pool=pool)(x=np.ones(7, np.float32))[0], np.full(7, 3, np.float32))

    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated SVE/SME environment')
    def test_sve_and_sme_both_backends(self):
        target = Target.host()
        x = input_tensor('x', (11, 7))
        self.check(Kernel('sve', x * 2), {'x': np.ones((11, 7), np.float32)},
                   Schedule(threads=2, matrix_engine='sve', tile=(1, target.sve_bits // 16, 1)))
        a, b = input_tensor('a', (33, 13)), input_tensor('b', (13, 17))
        self.check(Kernel('sme', (a @ b + 1).relu()),
            {'a': np.ones((33, 13), np.float32), 'b': np.ones((13, 17), np.float32)},
            Schedule(threads=2, matrix_engine='sme', tile=(target.sme_bits // 32, target.sme_bits // 16, 32)))


if __name__ == '__main__': unittest.main()
