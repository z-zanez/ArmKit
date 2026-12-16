"""The expert C workflow must not mutate authenticated cache artifacts."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from aks.runtime import Compiler


def example():
    path = Path(__file__).resolve().parents[1] / 'examples' / 'editable_c.py'
    spec = importlib.util.spec_from_file_location('editable_c_example', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EditableCExampleTests(unittest.TestCase):
    def test_rejects_foreign_host_before_compilation(self):
        module = example()
        with patch.object(module.platform, 'system', return_value='Windows'), \
                patch.object(module, 'Compiler', side_effect=AssertionError('must not compile')):
            with self.assertRaisesRegex(RuntimeError, 'natively on LX2'):
                module.create_experiment('unused-experiment')


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated LX2 compiler and SME')
class NativeEditableCExampleTests(unittest.TestCase):
    def test_edit_build_replay_and_workspace_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'editable-c'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root / 'cache')
            for engine in ('scalar', 'sve', 'sme'):
                directory = root / engine
                record = example().create_experiment(directory, compiler=compiler, engine=engine)
                cached = Path(record['original_cache_library']).parent
                before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in cached.iterdir() if p.is_file()}
                with self.assertRaises(FileExistsError):
                    example().create_experiment(directory, compiler=compiler, engine=engine)
                source = directory / 'kernel.c'
                original = source.read_text()
                evidence = []

                def build_and_run(label, expected=0):
                    built = subprocess.run(['sh', str(directory / 'build.sh')], capture_output=True,
                                           text=True, timeout=180)
                    (directory / (label + '-build.log')).write_text(built.stdout + built.stderr)
                    self.assertEqual(built.returncode, 0, built.stderr)
                    ran = subprocess.run([str(directory / 'verify'), str(directory / 'kernel.so')],
                                         capture_output=True, text=True, timeout=60)
                    self.assertEqual(ran.returncode, expected, ran.stdout + ran.stderr)
                    evidence.append({'stage': label, 'returncode': ran.returncode,
                                     'stdout': ran.stdout, 'stderr': ran.stderr,
                                     'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                                     'library_sha256': hashlib.sha256((directory/'kernel.so').read_bytes()).hexdigest()})
                    return ran

                self.assertIn('EDITABLE_C_PASS', build_and_run('original').stdout)
                edited, count = re.subn(r'(?m)^(\s*)(for\s*\()',
                                        r'\1#pragma clang loop unroll(disable)\n\1\2', original, count=1)
                self.assertEqual(count, 1)
                source.write_text(edited)
                self.assertIn('EDITABLE_C_PASS', build_and_run('edited').stdout)
                invalid, count = re.subn(r'(aks_workspace_size\s*\([^)]*\)\s*\{\s*return\s+)[^;]+;',
                                        rf'\g<1>{record["workspace_bytes"] + 64};', edited, count=1)
                self.assertEqual(count, 1)
                source.write_text(invalid)
                self.assertIn('contract mismatch', build_and_run('invalid-workspace', 3).stderr)
                source.write_text(edited)
                build_and_run('restored')
                self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in cached.iterdir() if p.is_file()})
                self.assertEqual((directory/'original/kernel.c').read_text(), original)
                (directory/'verification.json').write_text(json.dumps(evidence, indent=2) + '\n')


if __name__ == '__main__':
    unittest.main()
