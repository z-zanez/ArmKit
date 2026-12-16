"""Fault injection at native artifact publication boundaries."""
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm required')
class CacheBuildCrashTests(unittest.TestCase):
    def test_rebuild_after_death_before_library_or_manifest_publication(self):
        code = '''import ctypes, json, os, sys, time
from pathlib import Path
from unittest.mock import patch
from aks.runtime import Compiler, file_hash
import aks.runtime
root, phase = Path(sys.argv[1]), sys.argv[2]
compiler = Compiler(cache_dir=root)
source = 'int cache_probe(void) { return 7; }'
metadata = dict(flags=['-O2', '-shared', '-fPIC'], toolchain=compiler.identity)
run, replace = aks.runtime.subprocess.run, os.replace
def pause():
    print('PUBLICATION_BOUNDARY', flush=True)
    time.sleep(120)
def wrapped_run(command, *args, **kwargs):
    result = run(command, *args, **kwargs)
    if phase == 'library' and '-o' in command and result.returncode == 0:
        pause()
    return result
def wrapped_replace(source, destination):
    result = replace(source, destination)
    if phase == 'manifest' and Path(destination).name == 'kernel.so':
        pause()
    return result
with patch('aks.runtime.subprocess.run', side_effect=wrapped_run), patch('aks.runtime.os.replace', side_effect=wrapped_replace):
    library, saved = compiler._build_artifact(source, 'c', metadata)
assert file_hash(library) == saved['library_sha256']
assert ctypes.CDLL(str(library)).cache_probe() == 7
print('CACHE_CRASH_RECOVERED', flush=True)
'''
        with tempfile.TemporaryDirectory(dir=os.environ.get('AKS_TEST_ARTIFACTS')) as directory:
            for phase in ('library', 'manifest'):
                with self.subTest(phase=phase):
                    root = Path(directory) / phase
                    child = subprocess.Popen([sys.executable, '-B', '-c', code, str(root), phase],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    try:
                        ready, _, _ = select.select([child.stdout], [], [], 120)
                        self.assertTrue(ready, 'build did not reach publication boundary')
                        self.assertEqual(child.stdout.readline().strip(), 'PUBLICATION_BOUNDARY')
                        child.kill()
                        child.wait(timeout=10)
                    finally:
                        if child.poll() is None:
                            child.kill()
                        child.communicate(timeout=10)
                    self.assertEqual(len(list(root.glob('*/kernel.so'))), int(phase == 'manifest'))
                    self.assertFalse(list(root.glob('*/artifact.json')))
                    result = subprocess.run([sys.executable, '-B', '-c', code, str(root), 'resume'],
                                            capture_output=True, text=True, timeout=120)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('CACHE_CRASH_RECOVERED', result.stdout)
