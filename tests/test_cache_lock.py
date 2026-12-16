"""Process lifetime and shared-cache exclusion, without native compilation."""
from concurrent.futures import ThreadPoolExecutor
import inspect
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time
import unittest

from aks.runtime import cache_lock


@unittest.skipUnless(os.name == 'posix', 'POSIX cache locking')
class CacheLockTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.key = self.root / 'artifact'

    def child(self, code, *args):
        process = subprocess.Popen([sys.executable, '-B', '-c', code, str(self.key), *args],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        def finish():
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=10)
        self.addCleanup(finish)
        return process

    def ready(self, process):
        ready, _, _ = select.select([process.stdout], [], [], 30)
        self.assertTrue(ready, 'child did not acquire lock')
        self.assertEqual(process.stdout.readline().strip(), 'LOCKED')

    def test_exception_release_and_stable_inode(self):
        with self.assertRaisesRegex(ValueError, 'body'):
            with cache_lock(self.key):
                inode = self.key.with_suffix('.lock').stat().st_ino
                raise ValueError('body')
        with cache_lock(self.key, timeout=0):
            self.assertEqual(self.key.with_suffix('.lock').stat().st_ino, inode)

    def test_busy_timeout_does_not_steal_live_lock(self):
        with cache_lock(self.key):
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                with cache_lock(self.key, timeout=.08):
                    self.fail('entered live lock')
            self.assertGreaterEqual(time.monotonic() - started, .08)
            with self.assertRaises(TimeoutError):
                with cache_lock(self.key, timeout=0):
                    self.fail('stole live lock')
        with cache_lock(self.key, timeout=0):
            pass

    def test_killed_process_releases_lock_without_file_cleanup(self):
        holder = self.child('''from pathlib import Path
import sys, time
from aks.runtime import cache_lock
with cache_lock(Path(sys.argv[1])):
    print('LOCKED', flush=True)
    time.sleep(120)
''')
        self.ready(holder)
        with self.assertRaises(TimeoutError):
            with cache_lock(self.key, timeout=.02):
                self.fail('entered held lock')
        holder.kill()
        holder.wait(timeout=10)
        self.assertTrue(self.key.with_suffix('.lock').is_file())
        with cache_lock(self.key, timeout=1):
            pass

    def test_concurrent_processes_publish_once_and_observe_complete_record(self):
        code = '''from pathlib import Path
import sys, time
from aks.runtime import cache_lock
key = Path(sys.argv[1])
with cache_lock(key, timeout=20):
    if not key.exists():
        time.sleep(.05)
        key.write_text('complete record')
        print('BUILT', flush=True)
    assert key.read_text() == 'complete record'
'''
        workers = [self.child(code) for _ in range(6)]
        outputs = []
        for process in workers:
            out, err = process.communicate(timeout=30)
            self.assertEqual(process.returncode, 0, err)
            outputs.append(out)
        self.assertEqual(sum('BUILT' in out for out in outputs), 1)

    def test_threads_exclude_each_other_with_independent_opens(self):
        active, visits = 0, []
        def visit(index):
            nonlocal active
            with cache_lock(self.key, timeout=5):
                active += 1
                self.assertEqual(active, 1)
                time.sleep(.01)
                visits.append(index)
                active -= 1
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(visit, range(12)))
        self.assertEqual(sorted(visits), list(range(12)))

    def test_independent_keys_do_not_block(self):
        with cache_lock(self.key):
            with cache_lock(self.root / 'another', timeout=0):
                pass

    def test_legacy_directory_is_preserved(self):
        lock = self.key.with_suffix('.lock')
        lock.mkdir()
        with self.assertRaisesRegex(IsADirectoryError, 'legacy cache lock directory'):
            with cache_lock(self.key, timeout=0):
                self.fail('bypassed legacy builder')
        self.assertTrue(lock.is_dir())

    def test_wait_budget_exceeds_two_compiler_timeouts(self):
        self.assertGreater(inspect.signature(cache_lock).parameters['timeout'].default, 240)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm required')
class NativeCacheBuildTests(unittest.TestCase):
    def test_concurrent_build_and_cache_hit(self):
        code = '''import json, os, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from aks.runtime import Compiler, file_hash
import aks.runtime
root, backend = Path(sys.argv[1]), sys.argv[2]
compiler = Compiler(cache_dir=root / 'cache')
kernel = Kernel('concurrent_cache', input_tensor('x', (17,)) + 2)
schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
original = aks.runtime.subprocess.run
def record(command, *args, **kwargs):
    if '-o' in command:
        with (root / 'builds').open('a') as stream:
            stream.write(str(os.getpid()) + '\\n')
    return original(command, *args, **kwargs)
with patch('aks.runtime.subprocess.run', side_effect=record):
    executable = compiler.build(kernel, backend=backend, schedule=schedule, target=Target.host())
values = np.arange(17, dtype='f4')
np.testing.assert_array_equal(executable(x=values)[0], values + 2)
print(json.dumps(dict(library=str(executable.library), sha256=file_hash(executable.library))))
'''
        with tempfile.TemporaryDirectory(dir=os.environ.get('AKS_TEST_ARTIFACTS')) as directory:
            for backend in ('c', 'llvm'):
                root = Path(directory) / backend
                root.mkdir()
                records = []
                for round_ in range(2):
                    processes = [subprocess.Popen([sys.executable, '-B', '-c', code, str(root), backend],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(4)]
                    try:
                        for process in processes:
                            out, err = process.communicate(timeout=180)
                            self.assertEqual(process.returncode, 0, err)
                            records.append(out.strip())
                    finally:
                        for process in processes:
                            if process.poll() is None:
                                process.kill()
                            process.communicate(timeout=10)
                    self.assertEqual(len((root / 'builds').read_text().splitlines()), 1)
                self.assertEqual(len(set(records)), 1)
