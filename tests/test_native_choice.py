"""Scheduled compiler-free C consumers of complete guarded execution choices."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest
from unittest.mock import patch

from aks.native_choice import choice_spec, emit_choice, export_native_choice
from aks.plan_choice_bundle import ChoiceBundle
from aks.runtime import Compiler, file_hash


@unittest.skipUnless(os.environ.get('AKS_NATIVE_CHOICE_FIXTURES'), 'requires scheduled LX2 choice fixtures')
class NativeChoiceDeploymentTests(unittest.TestCase):
    def test_c_only_choices(self):
        original = Path(os.environ['AKS_NATIVE_CHOICE_FIXTURES'])
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'native-choice'
        root.mkdir(parents=True)
        compiler = Compiler()
        native = Path(__import__('aks').__file__).parent / 'native'
        include = root / 'include/aks'
        include.mkdir(parents=True)
        for name in ('choice.h', 'deployment.h', 'pool.h'):
            shutil.copyfile(native / name, include / name)
        probe = root / 'consumer'
        command = [compiler.identity['compiler'], *compiler.toolchain.flags, '-std=c11', '-O2', '-pthread',
            '-I'+str(include.parent), str(Path(__file__).with_name('native_choice_probe.c')), '-ldl', '-o', str(probe)]
        compiled = subprocess.run(command, capture_output=True, text=True, timeout=120)
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        paths = sorted(original.glob('*/choice.json'))
        self.assertEqual(len(paths), 12)
        records = []
        environment = dict(os.environ, PATH='/aks-no-compiler-or-python', PYTHONPATH='', PYTHONHOME='')
        with patch.object(Compiler, 'build', side_effect=AssertionError('numerical compilation')):
            for path in paths:
                source = ChoiceBundle(path.parent)
                spec = choice_spec(source)
                emitted = emit_choice(spec)
                self.assertEqual(emitted, emit_choice(json.loads(json.dumps(spec))))
                self.assertNotIn(str(source.directory), emitted)
                for field, value in (('owner', True), ('owner', -1), ('workers', 1),
                                     ('workspace_bytes', -1), ('version', True), ('branches', ['../escape'])):
                    bad = copy.deepcopy(spec)
                    bad[field] = value
                    with self.assertRaises(ValueError): emit_choice(bad)
                name = path.parent.name
                exported = export_native_choice(source, root / (name+'-export'), compiler=compiler)
                moved = exported.rename(root / name)
                with self.assertRaises(FileExistsError): export_native_choice(source, moved, compiler=compiler)
                args = [str(probe), str(moved / 'runtime/choice.so'), str(moved), 'matrix']
                outcome = subprocess.run(args, capture_output=True, text=True, env=environment, timeout=100)
                (root / (name+'.stdout')).write_text(outcome.stdout)
                (root / (name+'.stderr')).write_text(outcome.stderr)
                self.assertEqual(outcome.returncode, 0, outcome.stdout+outcome.stderr)
                self.assertIn('NATIVE_CHOICE_C_PASS', outcome.stdout)
                expected = [f'NATIVE_CHOICE_LAYOUT_PASS {i} {int(i!=0)}' for i in range(5)]
                self.assertTrue(all(line in outcome.stdout for line in expected))
                self.assertIn('NATIVE_CHOICE_STRESS_PASS 0 ', outcome.stdout)
                self.assertIn('NATIVE_CHOICE_STRESS_PASS 1 ', outcome.stdout)
                targets = [moved / 'selector.c']
                for index, branch in enumerate(source.branches):
                    binary = next(iter(branch.manifest['libraries'].values()))['library']
                    targets.append(moved / f'plans/{index}' / binary)
                for target in targets:
                    saved = target.read_bytes()
                    target.write_bytes(saved+b'changed')
                    try:
                        rejected = subprocess.run([*args[:-1], 'reject'], capture_output=True,
                                                  text=True, env=environment, timeout=100)
                        self.assertEqual(rejected.returncode, 0, rejected.stdout+rejected.stderr)
                        self.assertIn('NATIVE_CHOICE_REJECT_PASS', rejected.stdout)
                    finally:
                        target.write_bytes(saved)
                link = root / (name+'-link')
                link.symlink_to(moved, target_is_directory=True)
                try:
                    rejected = subprocess.run([args[0], args[1], str(link)+'/', 'reject'],
                        capture_output=True, text=True, env=environment, timeout=100)
                    self.assertEqual(rejected.returncode, 0, rejected.stdout+rejected.stderr)
                finally:
                    link.unlink()
                checked = ChoiceBundle(moved)
                self.assertEqual(checked.manifest, source.manifest)
                adapter = json.loads((moved / 'native.json').read_text())
                for relative, digest in adapter['files'].items():
                    self.assertEqual(file_hash(moved / relative), digest)
                source._validate()
                records.append(dict(name=name, layouts=5, selections=[0, 1, 1, 1, 1],
                    source=str(source.directory), choice_sha256=file_hash(path),
                    adapter_sha256=file_hash(moved / 'runtime/choice.so'),
                    corruption_rejections=3, linked_root_rejected=True, c_only=True,
                    thread_count_checked=True, cross_branch_concurrency=True, cancellation=True,
                    metadata_owned=True, fork_rejected=True))
                print('NATIVE_CHOICE_CASE_PASS', name, flush=True)
        (root / 'results.json').write_text(json.dumps(dict(cases=records, numerical_compilation=False,
            performance_comparison=False, release_accepted=False, consumer_sha256=file_hash(probe)), indent=2)+'\n')


if __name__ == '__main__': unittest.main(verbosity=2)
