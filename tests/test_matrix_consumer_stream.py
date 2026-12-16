"""Closed map/sum/matrix streams preserve ordering, snapshots and bounds."""
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from aks import Buffer, Schedule, jit, load_block, store_block, program_id
from aks import consumer_matrix_stream as stream
from aks.region_sme import RegionSMELowerer
from aks.region_sme import matrix_features
from aks.lowering import Instruction


def mapped(x: Buffer, w: Buffer, output: Buffer, escape: Buffer, escaped=False):
    right = load_block(w, (0, 0), w.shape)
    value = (load_block(x, (0, 0), x.shape) * .1).exp()
    total = value.sum(0, keepdims=True, order='ordered')
    result = value.T @ right + total.T
    store_block(output, (0, 0), result)
    if escaped:
        store_block(escape, (0, 0), value)


def shared_recurrence(x: Buffer,w: Buffer,out: Buffer,steps):
    head,start=program_id(1),program_id(0)*16
    state=load_block(x,(head,0,start),(1,64,16)).reshape(64,16)
    for step in range(steps):
        right=load_block(w,(head,step,0,0),(1,1,64,64)).reshape(64,64)
        value=state.exp()
        total=value.sum(0,keepdims=True,order='ordered')
        state=((value.T@right+total.T)*.001).T
    store_block(out,(head,start,0),state.T.reshape(1,16,64))


class MatrixConsumerStreamPolicyTests(unittest.TestCase):
    def test_unrelated_driver_does_not_select_matrix_stream(self):
        self.assertIsNone(stream.lower(object(), (), ()))

    def test_stream_requires_fa64_without_changing_ordinary_vector_requirements(self):
        body=[Instruction('arm_stream',attrs={'mapped_consumer':True})]
        self.assertIn('sme-fa64',matrix_features(SimpleNamespace(setup=[],body=body)))
        self.assertNotIn('sme-fa64',matrix_features(SimpleNamespace(setup=[],body=[Instruction('arm_fexpa')])))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm required')
class MatrixConsumerStreamNativeTests(unittest.TestCase):
    def test_shared_and_legacy_bundles_replay_without_compiler(self):
        from aks import CpuTopology, FunctionBundle
        from aks.grid_shared_packing import lower
        from aks.grid_shared_launch import compile_shared_grid
        from aks.runtime import Compiler
        from aks.pool import NativePool
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'stream-bundles'
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(110222)
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='single-numa'),compiler=compiler) as pool:
            for backend in ('c','llvm'):
                x=rng.normal(0,.1,(8,64,64)).astype('f4')
                w=rng.normal(0,.01,(8,3,64,64)).astype('f4')
                out=np.empty_like(x)
                schedule=Schedule(matrix_engine='sme',tile=(16,64,32),workspace_reuse=True,state_rotation=True)
                with jit(shared_recurrence,compiler=compiler,pool=pool,backend=backend,schedule=schedule) as fn:
                    ordinary=replace(fn[(4,8)].compile(x,w,out,3),_shared=None)
                    with ordinary.prepare(x,w,out,3) as call: call()
                    expected=out.copy()
                    for enabled in (False,True):
                        plan=lower(ordinary.kernel,ordinary.core.schedule,pool.target,ordinary.grid,
                                   domain_workers=2,_matrix_streams=enabled)
                        self.assertIsNotNone(plan)
                        compiled=compile_shared_grid(ordinary,_plan=plan)
                        with compiled.prepare(x,w,out,3) as call: call()
                        np.testing.assert_array_equal(out.view('u4'),expected.view('u4'))
                        path=compiled.export(root/f'{backend}-{enabled}')
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('replay compiled')):
                            bundle=FunctionBundle(path)
                            self.assertEqual(bundle.manifest['shared_grid']['version'],8 if enabled else 4)
                            with bundle.load(pool=pool) as entry:
                                out.fill(np.nan); entry(x,w,out,3)
                                np.testing.assert_array_equal(out.view('u4'),expected.view('u4'))

    def test_fresh_inputs_ordered_sum_special_values_and_guards(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'matrix-stream')
        rng = np.random.default_rng(110221)
        for backend in ('c', 'llvm'):
            for rows, width, columns, escaped in ((33,32,64,False), (64,48,64,False),
                    (17,16,64,False), (33,31,64,False), (33,32,63,False), (33,32,64,True)):
                with self.subTest(backend=backend,shape=(rows,width,columns),escaped=escaped):
                    x=guarded_copy(rng.normal(0,.4,(rows,width)).astype('f4'))
                    w=guarded_copy(rng.normal(0,.1,(rows,columns)).astype('f4'))
                    out=guarded_empty((width,columns),'f4')
                    extra=guarded_empty(x.array.shape,'f4')
                    args=(x.array,w.array,out.array,extra.array,escaped)
                    choices=[]
                    original=stream.lower
                    def record(*args,**kwargs):
                        value=original(*args,**kwargs)
                        if value is not None: choices.append(True)
                        return value
                    with jit(mapped,compiler=compiler,backend=backend) as control_entry, \
                         jit(mapped,compiler=compiler,backend=backend) as entry:
                        with patch.object(RegionSMELowerer,'streamed_fp32_enabled',False,create=True):
                            baseline=control_entry.compile(*args)
                        with patch.object(RegionSMELowerer,'streamed_fp32_enabled',True,create=True), \
                             patch.object(stream,'lower',record):
                            candidate=entry.compile(*args)
                        expected_selection=not escaped and width%16==0 and columns==64
                        self.assertEqual(bool(choices),expected_selection)
                        workspace=guarded_empty(candidate.workspace_bytes+4,'u1')
                        with baseline.prepare(*args) as control, \
                             candidate.prepare(*args,workspace=workspace.array[4:]) as call:
                            for replay in range(3):
                                if replay==2: x.array.flat[:5]=[-100.,80.,np.nan,np.inf,-np.inf]
                                control(); expected=out.array.copy(); out.array.fill(np.nan)
                                call()
                                np.testing.assert_allclose(out.array,expected,rtol=3e-6,atol=3e-6,equal_nan=True)
                                finite=np.isfinite(expected)
                                np.testing.assert_array_equal(out.array[finite].view('u4'),expected[finite].view('u4'))
                                if replay<2:
                                    p=np.exp(x.array.astype('f8')*.1)
                                    np.testing.assert_allclose(out.array,p.T@w.array.astype('f8')+p.sum(0)[:,None],rtol=3e-5,atol=3e-5)
                                x.array[...] *= -.5; w.array[...] *= -.25
                            for guard in (x,w,out,extra,workspace): guard.check()


if __name__=='__main__': unittest.main()
