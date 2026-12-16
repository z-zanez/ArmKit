"""Direct shared FP32 panel preparation and versioned deployment replay."""
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from aks import Buffer,CpuTopology,FunctionBundle,jit,load_block,program_id,store_block
from aks.grid_shared_float import panel_width
from aks.grid_shared_launch import compile_shared_grid
from aks.grid_shared_packing import lower
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.testing import guarded_copy,guarded_empty


def recurrence(x: Buffer,weights: Buffer,output: Buffer,steps,repeats=1):
    head,start=program_id(1),program_id(0)*16
    dim=x.shape[2]
    value=load_block(x,(head,start,0),(1,16,dim)).reshape(16,dim)
    for step in range(steps):
        weight=load_block(weights,(head,step,0,0),(1,1,dim,dim)).reshape(dim,dim)
        for repeat in range(repeats):
            value=(weight@value.T).T*.125
    store_block(output,(head,start,0),value.reshape(1,16,dim))


class SharedFloatPanelPolicyTests(unittest.TestCase):
    def test_closed_full_vectors_only(self):
        target=SimpleNamespace(sve_bits=512,sme_bits=512)
        for rows,axis,dtype,expected in ((64,0,'f32',16),(32,0,'f32',16),
                (31,0,'f32',0),(16,0,'f32',0),(64,1,'f32',0),(64,0,'bf16',0)):
            record=SimpleNamespace(value=SimpleNamespace(shape=(rows,64),dtype=SimpleNamespace(value=dtype)),
                                   layout=SimpleNamespace(axis=axis))
            self.assertEqual(panel_width(record,target),expected)
            self.assertEqual(panel_width(record,SimpleNamespace(sve_bits=256,sme_bits=512)),0)
        record.value.dtype.value = 'f32'
        record.layout = None  # Scalar-prefix snapshots have no matrix layout.
        self.assertEqual(panel_width(record,target),0)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm execution')
class SharedFloatPanelNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'float-panels'
        cls.compiler=Compiler(cache_dir=cls.root/'cache')
        cls.pool=NativePool(4,cpus=CpuTopology.host().select(4,policy='single-numa'),compiler=cls.compiler)
    @classmethod
    def tearDownClass(cls): cls.pool.close()

    def build(self,backend,dim=64,enabled=True,repeats=1):
        rng=np.random.default_rng(20261103)
        x=guarded_copy(rng.normal(0,.3,(32,35,dim)).astype('f4'))
        w=guarded_copy(rng.normal(0,.1,(32,3,dim,dim)).astype('f4'))
        out=guarded_empty(x.array.shape,'f4')
        args=(x.array,w.array,out.array,3,repeats)
        fn=jit(recurrence,compiler=self.compiler,pool=self.pool,backend=backend)
        self.addCleanup(fn.close)
        ordinary=replace(fn[(3,32)].compile(*args),_shared=None)
        plan=lower(ordinary.kernel,ordinary.core.schedule,self.pool.target,ordinary.grid,
                   domain_workers=4,_float_panels=enabled)
        self.assertIsNotNone(plan)
        self.assertEqual([r.float_panel_width for r in plan.reads],[16 if enabled and dim%16==0 else 0])
        return ordinary,compile_shared_grid(ordinary,_plan=plan),args,(x,w,out)

    def test_direct_layout_native_replay_oracle_and_guards(self):
        for backend in ('c','llvm'):
            for dim in (32,64,80,31):
                with self.subTest(backend=backend,dim=dim),ExitStack() as scope:
                    ordinary,compiled,args,guards=self.build(backend,dim,repeats=2 if dim==64 else 1)
                    scratch=guarded_empty(compiled.workspace_bytes+4,'u1')
                    baseline=scope.enter_context(ordinary.prepare(*args))
                    call=scope.enter_context(compiled.prepare(*args,workspace=scratch.array[4:]))
                    for _ in range(2):
                        baseline(); expected=args[2].copy(); args[2].fill(np.nan)
                        call()
                        np.testing.assert_array_equal(args[2].view('u4'),expected.view('u4'))
                        oracle=args[0].astype('f8')
                        for step in range(3):
                            for repeat in range(args[4]): oracle=(oracle@args[1][:,step].transpose(0,2,1))*.125
                        np.testing.assert_allclose(args[2],oracle,atol=2e-6,rtol=3e-5)
                        args[0][...] *= -.5; args[1][...] *= -.25
                    for guard in (*guards,scratch): guard.check()
                    with self.assertRaises(ValueError): compiled.prepare(args[0],args[1],args[0],3,args[4])

    def test_panel_and_legacy_bundles_without_compilation(self):
        for backend in ('c','llvm'):
            for enabled in (False,True):
                with self.subTest(backend=backend,enabled=enabled):
                    ordinary,compiled,args,_=self.build(backend,enabled=enabled)
                    with compiled.prepare(*args) as call: call()
                    expected=args[2].copy()
                    path=compiled.export(self.root/f'bundle-{backend}-{enabled}')
                    with ExitStack() as guards:
                        for name in ('__init__', 'build', '_build_artifact'):
                            guards.enter_context(patch.object(Compiler, name, side_effect=AssertionError(name)))
                        guards.enter_context(patch('subprocess.run', side_effect=AssertionError('external compiler')))
                        bundle=FunctionBundle(path)
                        self.assertEqual(bundle.manifest['shared_grid']['version'],7 if enabled else 4)
                        with bundle.load(pool=self.pool) as loaded:
                            args[2].fill(np.nan); loaded(*args)
                            np.testing.assert_array_equal(args[2].view('u4'),expected.view('u4'))
                    if enabled:
                        manifest=Path(path)/'function.json'; original=manifest.read_text()
                        data=json.loads(original)
                        try:
                            stage=data['shared_grid']['stages'][-1]['artifact']['metadata']
                            stage['execution_resources']=compiled.function.resources.to_dict()
                            manifest.write_text(json.dumps(data))
                            with self.assertRaises(ValueError): FunctionBundle(path)
                            del stage['execution_resources']
                            data['shared_grid']['layout']['reads'][0]['float_panel_width']=32
                            manifest.write_text(json.dumps(data))
                            with self.assertRaises(ValueError): FunctionBundle(path)
                        finally: manifest.write_text(original)

if __name__=='__main__': unittest.main()
