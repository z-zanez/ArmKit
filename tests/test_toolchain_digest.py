from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import select
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import toolchain_digest as digest
from aks.runtime import Toolchain, file_hash


class ToolchainDigestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.compiler = self.root / 'compiler'
        self.compiler.write_bytes(b'first compiler')
        digest._after_fork()
        self.addCleanup(digest._after_fork)

    def test_successful_hash_reused_and_entries_bounded(self):
        files = [self.compiler]
        for index in range(digest._LIMIT):
            item = self.root / str(index)
            item.write_bytes(str(index).encode())
            files.append(item)
        time.sleep(2.1)
        with patch('aks.runtime.file_hash', wraps=file_hash) as read:
            expected = digest.compiler_digest(self.compiler)
            for _ in range(5):
                self.assertEqual(digest.compiler_digest(self.compiler), expected)
            self.assertEqual(read.call_count, 1)
            for item in files[1:]:
                digest.compiler_digest(item)
            self.assertEqual(len(digest._entries), digest._LIMIT)
            digest.compiler_digest(self.compiler)
            self.assertEqual(read.call_count, digest._LIMIT + 2)

    def test_in_place_edit_with_restored_mtime_and_atomic_replacement(self):
        time.sleep(2.1)
        first = digest.compiler_digest(self.compiler)
        self.assertTrue(digest._entries)
        before = self.compiler.stat()
        self.compiler.write_bytes(b'other compiler')
        os.utime(self.compiler, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertNotEqual(digest.compiler_digest(self.compiler), first)
        replacement = self.root / 'replacement'
        replacement.write_bytes(b'newer compiler')
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        replacement.replace(self.compiler)
        self.assertEqual(digest.compiler_digest(self.compiler), file_hash(self.compiler))
        self.compiler.unlink()
        with self.assertRaises(FileNotFoundError):
            digest.compiler_digest(self.compiler)

    def test_changed_during_hash_not_published_and_failure_retried(self):
        def change(path):
            value = file_hash(path)
            Path(path).write_bytes(b'a changed compiler of different length')
            return value
        with patch('aks.runtime.file_hash', side_effect=change):
            with self.assertRaisesRegex(OSError, 'changed while computing'):
                digest.compiler_digest(self.compiler)
        self.assertFalse(digest._entries)
        with patch('aks.runtime.file_hash', side_effect=PermissionError('unreadable')):
            with self.assertRaises(PermissionError):
                digest.compiler_digest(self.compiler)
        self.assertFalse(digest._entries)
        self.assertEqual(digest.compiler_digest(self.compiler), file_hash(self.compiler))

    def test_concurrent_queries_hash_only_once(self):
        time.sleep(2.1)
        with patch('aks.runtime.file_hash', wraps=file_hash) as read:
            with ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(lambda _: digest.compiler_digest(self.compiler), range(32)))
            self.assertEqual(read.call_count, 1)
        self.assertEqual(len(set(results)), 1)

    def test_live_version_target_flags_and_owned_results(self):
        time.sleep(2.1)
        replies = [SimpleNamespace(stdout=value) for value in
                   ('first', 'target-one\n', 'second', 'target-two\n', 'third', 'target-three\n')]
        with patch('aks.runtime.subprocess.run', side_effect=replies) as run, \
             patch('aks.runtime.file_hash', wraps=file_hash) as read:
            first = Toolchain(str(self.compiler), ('--target=one',)).identity()
            first['flags'].append('caller edit')
            second = Toolchain(str(self.compiler), ('--target=two',)).identity()
            third = Toolchain(str(self.compiler), ('--target=two',)).identity()
            self.assertEqual((second['version'], second['triple']), ('second', 'target-two'))
            self.assertEqual(third['flags'], ['--target=two'])
            self.assertEqual(run.call_count, 6)
            self.assertEqual(run.call_args_list[3].args[0][1:], ['--target=two', '-dumpmachine'])
            self.assertEqual(read.call_count, 1)

    def test_resolved_compiler_symlink_change(self):
        other = self.root / 'other'
        other.write_bytes(b'other binary')
        link = self.root / 'clang'
        link.symlink_to(self.compiler)
        replies = SimpleNamespace(stdout='target')
        with patch('aks.runtime.subprocess.run', return_value=replies):
            first = Toolchain(str(link)).identity()
            link.unlink()
            link.symlink_to(other)
            second = Toolchain(str(link)).identity()
        self.assertNotEqual(first['compiler'], second['compiler'])
        self.assertNotEqual(first['sha256'], second['sha256'])

    def test_recent_files_are_rehashed_even_if_metadata_is_identical(self):
        signature = digest._signature(self.compiler)
        with patch.object(digest, '_signature', return_value=signature), \
             patch('aks.runtime.file_hash', wraps=file_hash) as read:
            first = digest.compiler_digest(self.compiler)
            self.compiler.write_bytes(b'other compiler')
            second = digest.compiler_digest(self.compiler)
            self.assertNotEqual(first, second)
            self.assertEqual(read.call_count, 2)
        self.assertFalse(digest._entries)

    @unittest.skipUnless(hasattr(os, 'fork'), 'requires fork')
    def test_child_does_not_inherit_locked_mutex_or_parent_cache(self):
        time.sleep(2.1)
        digest.compiler_digest(self.compiler)
        held, release = threading.Event(), threading.Event()
        def hold():
            with digest._lock:
                held.set()
                release.wait(10)
        thread = threading.Thread(target=hold)
        thread.start()
        self.assertTrue(held.wait(5))
        reader, writer = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                os.close(reader)
                assert not digest._entries
                value = digest.compiler_digest(self.compiler)
                os.write(writer, value.encode())
                os._exit(0)
            except BaseException:
                os._exit(1)
        os.close(writer)
        try:
            ready, _, _ = select.select([reader], [], [], 10)
            if not ready:
                os.kill(pid, 9)
            self.assertTrue(ready, 'child retained the parent lock')
            self.assertEqual(os.read(reader, 64).decode(), hashlib.sha256(b'first compiler').hexdigest())
        finally:
            release.set()
            thread.join(10)
            os.close(reader)
            _, status = os.waitpid(pid, 0)
        self.assertEqual(status, 0)
