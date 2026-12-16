"""Scheduled C-only whole-program deployment and legacy-adapter regression."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from aks import ProgramBundle, export_native_bundle, export_native_program
from aks.runtime import Compiler, file_hash


@unittest.skipUnless(os.environ.get('AKS_NATIVE_PROGRAM_BUNDLES'),'requires scheduled whole-program fixtures')
class NativeProgramExecutionTests(unittest.TestCase):
    def test_c_only_programs_and_legacy_shared_adapters(self):
        original = Path(os.environ['AKS_NATIVE_PROGRAM_BUNDLES'])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS',temporary))/'native-program'
            root.mkdir(parents=True)
            compiler = Compiler()
            native = Path(__import__('aks').__file__).parent/'native'
            include = root/'headers/aks'
            include.mkdir(parents=True)
            for name in ('deployment.h','program.h','pool.h'): shutil.copyfile(native/name,include/name)
            probes = []
            for name,source,defines in (('consumer','native_program_probe.c',[]),
                ('legacy-consumer','native_deployment_probe.c',['-DAKS_NATIVE_REPLAY_PROBE','-DAKS_NATIVE_SHARED_POOL_PROBE'])):
                command = [compiler.identity['compiler'],*compiler.toolchain.flags,'-std=c11','-O2','-pthread',*defines,
                    '-I'+str(include.parent),str(Path(__file__).with_name(source)),'-ldl','-o',str(root/name)]
                compiled = subprocess.run(command,capture_output=True,text=True,timeout=120)
                self.assertEqual(compiled.returncode,0,compiled.stderr)
                probes.append(root/name)
            environment = dict(os.environ,PATH='/aks-no-compiler-or-python',PYTHONPATH='',PYTHONHOME='')
            cases,legacy = [],[]
            paths = sorted(original.glob('*/program.json'))
            self.assertEqual(len(paths),80)
            with patch.object(Compiler,'build',side_effect=AssertionError('numerical compilation')):
                for path in paths:
                    name = path.parent.name
                    program = ProgramBundle(path.parent)
                    exported = export_native_program(program,root/(name+'-export'),compiler=compiler)
                    moved = exported.rename(root/name)
                    arguments = [str(probes[0]),str(moved/'runtime/program.so'),str(moved),'matrix']
                    result = subprocess.run(arguments,capture_output=True,text=True,env=environment,timeout=90)
                    self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                    self.assertIn('NATIVE_PROGRAM_C_PASS',result.stdout)
                    binary = next(iter(program._operators[0].manifest['libraries'].values()))['library']
                    target = moved/program.manifest['operators'][0]/binary
                    saved = target.read_bytes()
                    target.write_bytes(saved+b'changed')
                    try:
                        rejected = subprocess.run([*arguments[:-1],'reject'],capture_output=True,text=True,env=environment,timeout=45)
                        self.assertEqual(rejected.returncode,0,rejected.stdout+rejected.stderr)
                        self.assertIn('NATIVE_PROGRAM_REJECT_PASS',rejected.stdout)
                    finally:
                        target.write_bytes(saved)
                    link = root/(name+'-link')
                    link.symlink_to(moved,target_is_directory=True)
                    try:
                        rejected = subprocess.run([arguments[0],arguments[1],str(link)+'/', 'reject'],
                            capture_output=True,text=True,env=environment,timeout=45)
                        self.assertEqual(rejected.returncode,0,rejected.stdout+rejected.stderr)
                    finally:
                        link.unlink()
                    good,busy = map(int,result.stdout.strip().split()[-2:])
                    cases.append(dict(name=name,c_only=True,replays=3,guards=True,budget_rejected=True,
                        metadata_copied=True,readonly_rejected=True,fork_rejected=True,corrupt_binary_rejected=True,
                        linked_root_rejected=True,thread_count_checked=True,concurrent_success=good,concurrent_busy=busy,
                        adapter_sha256=file_hash(moved/'runtime/program.so'),program_manifest_sha256=file_hash(moved/'program.json')))
                    if name.endswith('-auto-branches'):
                        adapted = export_native_bundle(program._operators[0],root/(name+'-legacy'),compiler=compiler)
                        argv = [str(probes[1]),str(adapted/'runtime/operator.so'),str(adapted),'matrix',
                                str(adapted/'runtime/operator.so'),str(adapted)]
                        checked = subprocess.run(argv,capture_output=True,text=True,env=environment,timeout=90)
                        self.assertEqual(checked.returncode,0,checked.stdout+checked.stderr)
                        self.assertIn('NATIVE_SHARED_POOL_C_PASS',checked.stdout)
                        legacy.append(dict(name=name,stdout=checked.stdout,adapter_sha256=file_hash(adapted/'runtime/operator.so')))
                    print('NATIVE_PROGRAM_CASE_PASS',name,flush=True)
            self.assertEqual(len(legacy),20)
            (root/'results.json').write_text(json.dumps(dict(cases=cases,legacy=legacy,
                consumer_sha256=file_hash(probes[0]),legacy_consumer_sha256=file_hash(probes[1]),
                numerical_compilation=False,performance_comparison=False,release_accepted=False),indent=2)+'\n')


if __name__=='__main__': unittest.main()
