"""Execution state is the union of compiled exports, not the first workload."""
import json
import os
from pathlib import Path
import subprocess
import unittest

from aks import Schedule
from aks.cpp import compile_native,sdk


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeExecutionContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks import CpuTopology,Target
        from aks.runtime import Compiler
        cls.root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'execution-context'; cls.root.mkdir(parents=True)
        cls.compiler=Compiler(cache_dir=cls.root/'cache'); cls.target=Target.host()
        cls.cpus=CpuTopology.host().select(4,policy='single-numa'); cls.bundles={}
        sdk(cls.root/'sdk')
        cls.source=cls.root/'source.py'
        cls.source.write_text('def affine(x):\n    return x*2.+1.\n\ndef product(a,b):\n    return a@b+1.\n')

    @classmethod
    def bundle(cls,backend,workers,grid,matrix=False):
        key=(backend,workers,grid,matrix)
        if key in cls.bundles: return cls.bundles[key]
        name=f'{backend}-{workers}-{grid}-'+('sme' if matrix else 'sve')
        arguments=dict(a=dict(shape=[17,33],dtype='f32'),b=dict(shape=[33,19],dtype='f32')) if matrix else dict(x=dict(shape=[4097],dtype='f32'))
        data=dict(arguments=arguments,workers=workers,backend=backend,target=cls.target.to_dict(),
                  schedule=Schedule(matrix_engine='sme' if matrix else 'sve',
                      tile=(16,32,32) if matrix else (1,32,1),threads=workers if grid is None else 1).to_dict())
        if grid is not None: data['grid']=grid
        spec=cls.root/(name+'.json'); spec.write_text(json.dumps(data))
        destination=compile_native(cls.source,'product' if matrix else 'affine',spec,cls.root/name,compiler=cls.compiler)
        plan=json.loads((destination/'runtime'/('native_plan.json' if grid is None else 'grid_plan.json')).read_text())
        req=plan if grid is None else plan['requirements']
        if grid!=0:
            expected=(0,cls.target.sme_bits//8) if matrix else (cls.target.sve_bits//8,0)
            if (req['sve_bytes'],req['sme_bytes'])!=expected: raise AssertionError('fixture must require only one vector state')
        cls.bundles[key]=destination; return destination

    def probe(self,name):
        path=self.root/name
        if path.exists(): return path
        native=Path(__import__('aks').__file__).parent/'native'
        result=subprocess.run([self.compiler.identity['compiler'],*self.compiler.toolchain.flags,
            '-std=c++17','-O2','-Wall','-Wextra','-Werror','-I'+str(native),'-I'+str(self.root/'sdk/include'),
            str(Path(__file__).with_name(name+'.cpp')),'-lstdc++','-ldl','-pthread','-o',str(path)],
            capture_output=True,text=True,timeout=120)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        return path

    def execute(self,probe,paths,marker):
        result=subprocess.run([str(probe),*map(str,paths),*map(str,self.cpus)],
            env=dict(os.environ,PATH='/no-python-or-compiler',PYTHONPATH='',PYTHONHOME='',AKS_CC='/no-compiler'),
            capture_output=True,text=True,timeout=90)
        name='--'.join(p.name for p in paths)+'--'+probe.name
        (self.root/(name+'.stdout')).write_text(result.stdout); (self.root/(name+'.stderr')).write_text(result.stderr)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr); self.assertIn(marker,result.stdout)
        print(marker,name,flush=True)

    def test_configured_owner_reports_and_establishes_union(self):
        probe=self.probe('native_execution_state_probe')
        for backend in ('c','llvm'):
            for grid in (None,1):
                for matrix in (False,True):
                    owner=self.bundle(backend,4,grid,matrix)
                    other=self.bundle('llvm' if backend=='c' else 'c',2,1,not matrix)
                    self.execute(probe,(owner,other),'NATIVE_EXECUTION_STATE_PASS')

    def test_context_lifetime_and_independent_serial_exports(self):
        probe=self.probe('cpp_execution_context_probe')
        for backend in ('c','llvm'):
            serial=self.bundle(backend,1,None); empty=self.bundle(backend,4,0)
            for first_grid in (None,1):
                for second_grid in (None,1):
                    for workers in (2,4):
                        first=self.bundle(backend,4,first_grid)
                        second=self.bundle('llvm' if backend=='c' else 'c',workers,second_grid,True)
                        self.execute(probe,(first,second,serial,empty),'CPP_EXECUTION_CONTEXT_PASS')
