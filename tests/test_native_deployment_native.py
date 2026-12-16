"""Independent C process deployment; no Python or compiler in the consumer."""
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from aks import Kernel, OperatorBundle, Schedule, export_bundle, export_native_bundle, input_tensor
from aks.pool import NativePool
from aks.runtime import Compiler, file_hash
from test_preparation import matrix


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled native validation required')
class NativeDeploymentExecutionTests(unittest.TestCase):
    def test_independent_c_consumer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(os.environ.get('AKS_TEST_ARTIFACTS',temporary))/'native-deployment'
            root.mkdir(parents=True)
            compiler=Compiler()
            native=Path(__import__('aks').__file__).parent/'native'
            include=root/'headers/aks'
            include.mkdir(parents=True)
            for name in ('deployment.h','pool.h'): shutil.copyfile(native/name,include/name)
            probe=root/'consumer'
            command=[compiler.identity['compiler'],*compiler.toolchain.flags,'-std=c11','-O2',
                     '-I'+str(include.parent),str(Path(__file__).with_name('native_deployment_probe.c')),'-ldl','-o',str(probe)]
            compiled=subprocess.run(command,capture_output=True,text=True,timeout=120)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            env=dict(os.environ,PATH='/aks-no-compiler-or-python',PYTHONPATH='',PYTHONHOME='')
            records=[]
            def check(executable,name,mode):
                ordinary=export_bundle(executable,root/(name+'-bundle'))
                exported=export_native_bundle(ordinary,root/(name+'-native'),compiler=compiler)
                moved=exported.rename(root/(name+'-relocated'))
                arguments=[str(probe),str(moved/'runtime/operator.so'),str(moved),mode]
                result=subprocess.run(arguments,capture_output=True,text=True,env=env,timeout=45)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                self.assertIn('NATIVE_DEPLOYMENT_C_PASS',result.stdout)
                bundle=OperatorBundle(moved)
                path=moved/next(iter(bundle.manifest['libraries'].values()))['library']
                original=path.read_bytes()
                path.write_bytes(original+b'changed')
                try:
                    rejected=subprocess.run([*arguments[:-1],'reject'],capture_output=True,text=True,env=env,timeout=45)
                    self.assertEqual(rejected.returncode,0,rejected.stdout+rejected.stderr)
                finally: path.write_bytes(original)
                self.assertIn('NATIVE_DEPLOYMENT_REJECT_PASS',rejected.stdout)
                link=root/(name+'-link')
                link.symlink_to(moved,target_is_directory=True)
                try:
                    linked=subprocess.run([str(probe),arguments[1],str(link)+'/', 'reject'],
                                          capture_output=True,text=True,env=env,timeout=45)
                    self.assertEqual(linked.returncode,0,linked.stdout+linked.stderr)
                finally: link.unlink()
                records.append(dict(name=name,mode=mode,relocated=True,c_only=True,guard_checks=True,
                    corrupt_binary_rejected=True,linked_root_rejected=True,fork_rejected=True,
                    adapter_sha256=file_hash(moved/'runtime/operator.so')))
                print('NATIVE_DEPLOYMENT_CASE_PASS',name,flush=True)
            with NativePool(2,compiler=compiler) as pool:
                for backend in ('c','llvm'):
                    for kind in ('f32','i8','scaled','f16','bf16'):
                        graph=matrix('i8' if kind=='scaled' else kind,(17,19,37),block=(8,8,16) if kind=='scaled' else None)
                        base=Schedule(matrix_engine='sme',tile=(16,32,32),threads=2,task_shape=(16,16),
                            output_layout='strided',bf16_mode='sme-standard' if kind=='bf16' else 'strict')
                        for shared in (False,True):
                            schedule=replace(base,shared_packing=shared,task_policy='dynamic' if shared else 'static')
                            executable=compiler.build(graph,schedule=schedule,backend=backend,pool=pool)
                            check(executable,f'{kind}-{backend}-{int(shared)}','matrix')
                    for shape in ((7,),(0,7)):
                        x=input_tensor('x',shape)
                        graph=Kernel('native_pointwise',x*2+1)
                        executable=compiler.build(graph,backend=backend,schedule=Schedule(output_layout='strided'))
                        check(executable,f'pointwise-{backend}-{len(shape)}','pointwise')
            (root/'results.json').write_text(json.dumps(dict(cases=records,consumer_sha256=file_hash(probe),
                release_accepted=False,performance_comparison=False),indent=2)+'\n')


if __name__=='__main__': unittest.main()
