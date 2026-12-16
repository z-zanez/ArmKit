"""Independent ZA row/column masks for closed FP32 consumer streams."""
import os
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Buffer, Schedule, Target, TensorType, jit, load_block, store_block
from aks import consumer_matrix_stream
from aks.arm_pipeline import planned_arm_program
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.vector_phases import walk


SCHEDULE=Schedule(matrix_engine='sme',workspace_reuse=True,state_rotation=True)


def mapped(x:Buffer,w:Buffer,out:Buffer,totals:Buffer):
    right=load_block(w,(0,0),w.shape)
    p=(load_block(x,(0,0),x.shape)*.1).exp()
    total=p.sum(0,keepdims=True,order='ordered')
    product=p.T@right
    store_block(out,(0,0),product+total.T*.01)
    store_block(totals,(0,0),total)


def graph(k,m,n):
    types=tuple(TensorType(shape,'f32') for shape in ((k,m),(k,n),(m,n),(1,m)))
    with jit(mapped,schedule=SCHEDULE) as fn:
        bound,_,_=fn._bind(types,{},type_specs=True)
        kernel,_=fn._trace_bound(bound)
    return kernel


def shared_graph(n,q,k,d):
    from aks.block_policy import DEFAULT_POLICY
    from aks.grid_context import grid_scope
    from examples.source_block_attention import attention
    schedule=Schedule(matrix_engine='sme',_block_policy=DEFAULT_POLICY,_block_automatic=True)
    grid=((n+q-1)//q,8)
    kwargs=dict(query_rows=q,key_rows=k,probability_dtype='f32',exp_approximation='nonpositive-linear')
    with jit(attention,schedule=schedule) as fn:
        bound,_,_=fn._bind((TensorType((8,n,d),'f32'),)*4,kwargs,type_specs=True)
        with grid_scope(grid):kernel,_=fn._trace_bound(bound)
    return kernel,schedule,grid,kwargs


class ConsumerStreamTailTests(unittest.TestCase):
    def test_independent_masks_and_hardware_tile_capacity(self):
        for bits in (128,256,512):
            lanes=bits//32
            target=Target('aarch64-linux-gnu',features=('sve','sve2','sme','sme-f32f32','sme-fa64'),
                          sve_bits=bits,sme_bits=bits)
            schedule=replace(SCHEDULE,tile=(lanes,4*lanes,32))
            for m,n in ((lanes-1,lanes+1),(lanes+1,3*lanes-1),(2*lanes,4*lanes),(1,1)):
                kernel=graph(2*lanes+1,m,n)
                program=planned_arm_program(kernel,'c',schedule,target)
                streams=[i for i in walk(program.body) if i.attrs.get('mapped_consumer')]
                self.assertEqual(len(streams),1,(bits,m,n))
                mopa=[i for i in walk(streams[0].body) if i.op=='arm_mopa']
                self.assertEqual({i.attrs['tile'] for i in mopa},set(range((n+lanes-1)//lanes)))
                if m%lanes or n%lanes:
                    self.assertTrue(all(i.args[0]!=i.args[1] for i in mopa))
                for emitter in (ArmCEmitter(),ArmLLVMEmitter()):self.assertTrue(emitter.emit(program))
            program=planned_arm_program(graph(7,lanes+1,4*lanes+1),'c',schedule,target)
            self.assertFalse(any(i.attrs.get('mapped_consumer') for i in walk(program.body)))

    def test_tail_stream_avoids_probability_snapshot(self):
        target=Target('aarch64-linux-gnu',features=('sve','sve2','sme','sme-f32f32','sme-fa64'),
                      sve_bits=512,sme_bits=512)
        for k,m,n in ((33,17,19),(65,63,49),(32,31,64)):
            kernel=graph(k,m,n)
            current=planned_arm_program(kernel,'c',SCHEDULE,target)
            with patch.object(consumer_matrix_stream,'lower',return_value=None):
                old=planned_arm_program(kernel,'c',SCHEDULE,target)
            self.assertLess(current.workspace_bytes,old.workspace_bytes,(k,m,n))

    def test_shared_pipeline_preserves_independent_tail_masks(self):
        from aks.grid_shared_packing import lower
        from aks.grid_shared_launch import stage_sources
        from test_auto_schedule import offline_compiler
        from test_fp32_stream_policy import TARGET
        for sizes in ((96,31,32,64),(96,32,32,49),(128,17,32,64)):
            kernel,schedule,grid,_=shared_graph(*sizes)
            plan=lower(kernel,schedule,TARGET,grid,domain_workers=2)
            self.assertIsNotNone(plan)
            streams=[i for i in walk(plan.computation.body) if i.attrs.get('mapped_consumer')]
            self.assertTrue(streams)
            loops=[i for stream in streams for i in walk(stream.body) if i.attrs.get('fp32_map_pipeline')]
            self.assertTrue(loops)
            for loop in loops:
                mopa=[i for i in walk(loop.body) if i.op=='arm_mopa']
                self.assertTrue(mopa)
                self.assertTrue(all(i.args[0]!=i.args[1] for i in mopa))
            for backend in ('c','llvm'):self.assertTrue(tuple(stage_sources(plan,offline_compiler(),backend,TARGET)))

    def test_prepared_transpose_retains_existing_lowering(self):
        from test_fp32_stream_policy import TARGET
        for m,n in ((127,63),(128,64)):
            kernel=graph(257,m,n)
            for backend in ('c','llvm'):
                current=planned_arm_program(kernel,backend,SCHEDULE,TARGET)
                with patch.object(consumer_matrix_stream,'lower',return_value=None):
                    old=planned_arm_program(kernel,backend,SCHEDULE,TARGET)
                self.assertEqual(current.workspace_bytes,old.workspace_bytes)
                emitter=ArmCEmitter() if backend=='c' else ArmLLVMEmitter()
                self.assertEqual(emitter.emit(current),emitter.emit(old))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class ConsumerStreamTailNativeTests(unittest.TestCase):
    def test_changed_inputs_special_values_and_compiler_free_replay(self):
        import numpy as np
        from aks import FunctionBundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'consumer-stream-tails'
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(110351)
        for backend in ('c','llvm'):
            for k,m,n in ((7,3,5),(33,17,19),(65,63,49),(32,31,64),(17,33,1)):
                with self.subTest(backend=backend,shape=(k,m,n)):
                    guards=[guarded_copy(rng.normal(0,.2,shape).astype('f4'))
                            for shape in ((k,m),(k,n))]
                    outputs=[guarded_empty(shape,'f4') for shape in ((m,n),(1,m))]
                    args=tuple(g.array for g in (*guards,*outputs))
                    with jit(mapped,compiler=compiler,backend=backend,schedule=SCHEDULE) as old_fn, \
                         jit(mapped,compiler=compiler,backend=backend,schedule=SCHEDULE) as new_fn:
                        with patch.object(consumer_matrix_stream,'lower',return_value=None):
                            old=old_fn.compile(*args)
                        new=new_fn.compile(*args)
                        self.assertLess(new.workspace_bytes,old.workspace_bytes)
                        scratch=guarded_empty((max(new.workspace_bytes,old.workspace_bytes),),'u1')
                        with old.prepare(*args,workspace=scratch.array) as control,new.prepare(*args,workspace=scratch.array) as call:
                            for repeat in range(3):
                                guards[0].array[...]=rng.normal(0,.2,(k,m))
                                guards[1].array[...]=rng.normal(0,.2,(k,n))
                                if repeat==2:
                                    guards[0].array.flat[:min(6,k*m)]=[np.nan,np.inf,-np.inf,0.,-0.,1e-38][:min(6,k*m)]
                                control(); expected=[g.array.copy() for g in outputs]
                                for g in outputs:g.array.fill(np.nan)
                                call()
                                for a,g in zip(expected,outputs):
                                    np.testing.assert_array_equal(np.isnan(a),np.isnan(g.array))
                                    mask=~np.isnan(a)
                                    np.testing.assert_array_equal(a.view('u4')[mask],g.array.view('u4')[mask])
                                if repeat<2:
                                    p=np.exp(guards[0].array.astype('f8')*.1)
                                    np.testing.assert_allclose(outputs[0].array,p.T@guards[1].array.astype('f8')+p.sum(0)[:,None]*.01,rtol=3e-5,atol=3e-6)
                        path=new.export(root/f'{backend}-{k}-{m}-{n}')
                        guards[0].array[...]=rng.normal(0,.2,(k,m))
                        with old.prepare(*args) as control:control()
                        expected=[g.array.copy() for g in outputs]
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('deployment compiled')):
                            with FunctionBundle(path).load() as loaded:loaded(*args)
                        for a,g in zip(expected,outputs):np.testing.assert_array_equal(a.view('u4'),g.array.view('u4'))
                        for guard in (*guards,*outputs,scratch):guard.check()
                        print('CONSUMER_STREAM_TAIL_PASS',backend,k,m,n,old.workspace_bytes,new.workspace_bytes,flush=True)

    def test_shared_pipeline_replay_and_deployment(self):
        import numpy as np
        from aks import CpuTopology,FunctionBundle
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        from aks.grid_shared_packing import lower
        from aks.grid_shared_launch import compile_shared_grid
        from examples.source_block_attention import attention
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'shared-consumer-stream-tails'
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(110353)
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='single-numa'),compiler=compiler) as pool:
            for backend in ('c','llvm'):
                for sizes in ((96,31,32,64),(96,32,32,49),(128,17,32,64)):
                    n,q,k,d=sizes
                    _,schedule,grid,kwargs=shared_graph(*sizes)
                    inputs=[guarded_copy(rng.normal(0,.2,(8,n,d)).astype('f4')) for _ in range(3)]
                    out=guarded_empty((8,n,d),'f4')
                    args=tuple(g.array for g in inputs)+(out.array,)
                    with jit(attention,compiler=compiler,pool=pool,backend=backend,schedule=schedule) as fn:
                        raw=replace(fn[grid].compile(*args,**kwargs),_shared=None)
                        with patch.object(consumer_matrix_stream,'lower',return_value=None):
                            old_plan=lower(raw.kernel,raw.core.schedule,pool.target,grid,domain_workers=2)
                        new_plan=lower(raw.kernel,raw.core.schedule,pool.target,grid,domain_workers=2)
                        self.assertTrue(any(i.attrs.get('fp32_map_pipeline') for i in walk(new_plan.computation.body)))
                        old=compile_shared_grid(raw,_plan=old_plan);new=compile_shared_grid(raw,_plan=new_plan)
                        scratch=guarded_empty((max(old.workspace_bytes,new.workspace_bytes),),'u1')
                        with old.prepare(*args,**kwargs,workspace=scratch.array) as control,new.prepare(*args,**kwargs,workspace=scratch.array) as call:
                            for repeat in range(2):
                                for g in inputs:g.array[...]=rng.normal(0,.2,(8,n,d))
                                control();expected=out.array.copy();out.array.fill(np.nan);call()
                                np.testing.assert_array_equal(expected.view('u4'),out.array.view('u4'))
                                self.assertTrue(np.isfinite(out.array).all())
                        path=new.export(root/f'{backend}-{n}-{q}-{d}')
                        inputs[0].array[...]*=-.5
                        with old.prepare(*args,**kwargs) as control:control()
                        expected=out.array.copy()
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('deployment compiled')):
                            with FunctionBundle(path).load(pool=pool) as loaded:loaded(*args,**kwargs)
                        np.testing.assert_array_equal(expected.view('u4'),out.array.view('u4'))
                        for guard in (*inputs,out,scratch):guard.check()
                        print('SHARED_STREAM_TAIL_PASS',backend,*sizes,old.workspace_bytes,new.workspace_bytes,flush=True)


if __name__=='__main__':unittest.main()
