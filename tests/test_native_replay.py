"""Replay changed adapters over previously validated, unchanged numerical kernels."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from aks import OperatorBundle, export_native_bundle
from aks.runtime import Compiler, file_hash


@unittest.skipUnless(os.environ.get('AKS_NATIVE_REPLAY_BUNDLES'), 'requires scheduled native deployment fixtures')
class NativeReplayTests(unittest.TestCase):
    def test_prepared_consumer(self):
        original = Path(os.environ['AKS_NATIVE_REPLAY_BUNDLES'])
        cases = json.loads((original/'results.json').read_text())['cases']
        expected = {f'{k}-{b}-{s}' for k in ('f32','i8','scaled','f16','bf16') for b in ('c','llvm') for s in (0,1)}
        expected.update(f'pointwise-{b}-{n}' for b in ('c','llvm') for n in (1,2))
        self.assertEqual({r['name'] for r in cases}, expected)
        self.assertEqual(len(cases), 24)
        budget = os.environ.get('AKS_NATIVE_BUDGET_POOL_TESTS')=='1'
        shared = budget or os.environ.get('AKS_NATIVE_SHARED_POOL_TESTS')=='1'
        scope = 'native-budget-pool' if budget else ('native-shared-pool' if shared else 'native-replay')
        marker = 'NATIVE_BUDGET_POOL' if budget else ('NATIVE_SHARED_POOL' if shared else 'NATIVE_REPLAY')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/scope
            root.mkdir(parents=True)
            native = Path(__import__('aks').__file__).parent/'native'
            include = root/'headers/aks'
            include.mkdir(parents=True)
            for name in ('deployment.h','pool.h'): shutil.copyfile(native/name, include/name)
            compiler = Compiler()
            probe = root/'consumer'
            command = [compiler.identity['compiler'],*compiler.toolchain.flags,'-std=c11','-O2',
                '-DAKS_NATIVE_REPLAY_PROBE=1','-I'+str(include.parent),
                str(Path(__file__).with_name('native_deployment_probe.c')),'-ldl','-o',str(probe)]
            if shared: command.extend(['-DAKS_NATIVE_SHARED_POOL_PROBE=1','-pthread'])
            if budget: command.append('-DAKS_NATIVE_BUDGET_POOL_PROBE=1')
            result = subprocess.run(command,capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stderr)
            serial_probe = probe
            if shared:
                serial_probe = root/'serial-consumer'
                serial_command = [v for v in command if v not in
                                  ('-DAKS_NATIVE_SHARED_POOL_PROBE=1','-DAKS_NATIVE_BUDGET_POOL_PROBE=1')]
                serial_command[serial_command.index('-o')+1]=str(serial_probe)
                result = subprocess.run(serial_command,capture_output=True,text=True,timeout=120)
                self.assertEqual(result.returncode,0,result.stderr)
            exports = {}
            for case in cases:
                name=case['name']
                exports[name]=export_native_bundle(OperatorBundle(original/(name+'-relocated')),
                                                  root/(name+'-bundle'),compiler=compiler)
                print(marker+'_EXPORT_PASS',name,flush=True)
            if budget:
                from aks.function_bundle import FunctionBundle
                source = FunctionBundle(Path(os.environ['AKS_NATIVE_POOL_PROVIDER'])).native
                self.assertGreater(source.schedule.threads, 2)
                exports['budget-provider'] = export_native_bundle(source,root/'budget-provider',compiler=compiler)
            records = []
            providers = []
            env=dict(os.environ,PATH='/aks-no-compiler-or-python',PYTHONPATH='',PYTHONHOME='')
            if shared:
                for backend in ('c','llvm'):
                    name='f32-'+backend+'-0'; exported=exports[name]
                    result=subprocess.run([str(serial_probe),str(exported/'runtime/operator.so'),str(exported),'matrix'],
                        capture_output=True,text=True,timeout=60,env=env)
                    self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                    self.assertIn('NATIVE_REPLAY_C_PASS',result.stdout)
                    (root/(name+'-owned.stdout')).write_text(result.stdout)
                    providers.append(name)
            for case in cases:
                name = case['name']
                source = OperatorBundle(original/(name+'-relocated'))
                exported = exports[name]
                copied = OperatorBundle(exported)
                self.assertEqual(source.manifest,copied.manifest)
                hashes = {path:file_hash(exported/path) for path in source.manifest['files']}
                self.assertEqual(hashes,source.manifest['files'])
                uses_shared = shared and case['mode']=='matrix'
                arguments = [str(probe if uses_shared else serial_probe),str(exported/'runtime/operator.so'),str(exported),case['mode']]
                provider = None
                if uses_shared:
                    provider = 'budget-provider' if budget else 'f32-'+('llvm' if '-c-' in name else 'c')+'-0'
                    arguments.extend([str(exports[provider]/'runtime/operator.so'),str(exports[provider])])
                result = subprocess.run(arguments,capture_output=True,text=True,timeout=60,
                    env=env)
                (root/(name+'.stdout')).write_text(result.stdout)
                (root/(name+'.stderr')).write_text(result.stderr)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                self.assertIn('NATIVE_SHARED_POOL_C_PASS' if uses_shared else 'NATIVE_REPLAY_C_PASS',result.stdout)
                if budget and uses_shared:
                    self.assertIn('NATIVE_BUDGET_POOL_C_PASS',result.stdout)
                    self.assertIn('NATIVE_BUDGET_VIEWS_CPU_PASS',result.stdout)
                    self.assertIn('NATIVE_BUDGET_EXCLUSION_CANCEL_PASS',result.stdout)
                source._validate()
                copied._validate()
                records.append(dict(name=name,original_manifest_sha256=file_hash(source.directory/'manifest.json'),
                    adapter_sha256=file_hash(exported/'runtime/operator.so'),unchanged_files=hashes,
                    replay_checks=True,metadata_owned=True,owner_lifetime=True,fork_rejected=True))
                if shared: records[-1].update(shared_pool=uses_shared,provider=provider)
                if budget: records[-1].update(budget_view=uses_shared)
                print(marker+'_CASE_PASS',name,flush=True)
            (root/'results.json').write_text(json.dumps(dict(cases=records,consumer_sha256=file_hash(probe),
                serial_consumer_sha256=file_hash(serial_probe),providers=providers,
                performance_comparison=False,release_accepted=False),indent=2)+'\n')


if __name__=='__main__': unittest.main()
