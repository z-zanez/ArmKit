"""Reference-view preparation keeps logical bounds and root write exclusion."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import (Buffer, CpuTopology, ExecutionResources, FunctionBundle, Kernel,
                 jit, kernel, load, load_block, store, store_block, constant_table, program_id)
from aks.grid_context import grid_scope
from aks.grid_shared_packing import plan
from aks.source_memory import buffer_input, validate_bindings

def projection(a:Buffer,b:Buffer,out:Buffer,mode='reverse',rows=32,reduction=64):
    head,first=program_id(1),program_id(0)*rows
    if mode=='reverse':
        view=b[:,:,::-1]
    elif mode=='transpose':
        view=b.transpose(0,2,1)
    elif mode=='reshape':
        view=b.reshape(a.shape[0],a.shape[2],out.shape[2])
    elif mode=='broadcast':
        view=b.broadcast_to(a.shape[0],a.shape[2],out.shape[2])
    elif mode=='strided':
        view=b[:,:,1::2]
    else:
        view=b.transpose(0,2,1)[:,:,::-1].reshape(a.shape[0],a.shape[2],out.shape[2])
    columns=out.shape[2]
    acc=constant_table((0.,)).broadcast_to((rows,columns))
    for block in range((a.extent(2)+reduction-1)//reduction):
        x=load_block(a,(head,first,block*reduction),(1,rows,reduction)).reshape(rows,reduction)
        w=load_block(view,(head,block*reduction,0),(1,reduction,columns)).reshape(reduction,columns)
        acc=acc+x@w
    store_block(out,(head,first,0),acc.reshape(1,rows,columns))

def logical(b,mode):
    if mode=='reverse':return b[:,:,::-1]
    if mode=='transpose':return b.transpose(0,2,1)
    if mode=='reshape':return b.reshape(1,129,32)
    if mode=='broadcast':return np.broadcast_to(b,(1,129,32))
    if mode=='strided':return b[:,:,1::2]
    return b.transpose(0,2,1)[:,:,::-1].reshape(1,129,32)

def recurrence(x:Buffer,weights:Buffer,output:Buffer,kind='valid',dtype='f32'):
    first=program_id(0)*2
    value=load_block(x,(first,0),(2,3))
    view=weights[:,::-1]
    for iteration in range(4):
        if kind=='invalid':
            ignored=load(weights[:,:1],4)
        if kind=='masked':
            ignored=load(weights[:,:1],4,mask=False)
        if kind=='mutable':
            store(view,0,1.)
        w=load_block(view,(0,0),(3,3))
        if dtype=='i8':
            operand=value.cast(dtype,rounding='nearest_even',saturate=True)
        else:
            operand=value.cast(dtype)
        value=(operand@w).cast('f32')
    store_block(output,(first,0),value)

def trace(kind='valid',dtype='f32'):
    with grid_scope((64,)):
        return kernel(recurrence).trace(buffer_input('x',(127,3)),
            buffer_input('weights',(3,3),dtype),buffer_input('output',(127,3)),kind,dtype)

class SharedReferencePreparationTests(unittest.TestCase):
    def test_views_survive_source_roundtrip_and_precision(self):
        for dtype in ('f32','bf16','f16','i8'):
            graph=trace(dtype=dtype)
            for candidate in (graph,Kernel.from_json(graph.to_json())):
                notes=[]
                records=plan(candidate,(64,),floating=dtype=='f32',diagnostics=notes)
                self.assertTrue(records,(dtype,notes))
                self.assertEqual(len(records),1)
                self.assertEqual(records[0].axes,())
                self.assertTrue(any(n.op=='buffer_index' for n in Kernel('read',records[0].value).nodes))

    def test_subview_bounds_and_mutation(self):
        # Root offset four exists, but offset four of a three-element view does not.
        # The existing proof conservatively declines the masked form as well.
        for kind in ('invalid','masked','mutable'):
            notes=[]
            self.assertEqual(plan(trace(kind),(64,),floating=True,diagnostics=notes),())
            self.assertIn('mutable input' if kind=='mutable' else 'reference bounds',str(notes))

    def test_root_alias_is_still_rejected(self):
        array=np.ones((127,3),'f4')
        with self.assertRaisesRegex(ValueError,'cannot alias'):
            validate_bindings(trace(),dict(x=array,output=array,weights=np.ones((3,3),'f4'),
                                           _aks_grid_id_0=np.array(0,'i4')))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeSharedReferencePreparationTests(unittest.TestCase):
    def test_views_guards_special_values_and_compiler_free_replay(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'shared-reference-preparation'
        root.mkdir(parents=True)
        compiler=Compiler(cache_dir=root/'cache');rng=np.random.default_rng(26110691)
        modes={'reverse':(1,129,32),'transpose':(1,32,129),'reshape':(129,32),
               'broadcast':(1,129,1),'strided':(1,129,64),'composed':(1,32,129)}
        with NativePool(4,cpus=CpuTopology.host().select(4,policy='single-numa'),compiler=compiler) as pool:
            for backend in ('c','llvm'):
                for mode,bshape in modes.items():
                    guards=[guarded_copy(rng.normal(0,.1,s).astype('f4'))
                            for s in ((1,2049,129),bshape,(1,2049,32))]
                    arrays=tuple(g.array for g in guards)
                    with ExitStack() as stack:
                        plans=[]
                        for active in (False,True):
                            fn=stack.enter_context(jit(projection,compiler=compiler,pool=pool,backend=backend,
                                resources=ExecutionResources(pool.target,4,128<<10)))
                            if active:plans.append(fn[(65,1)].compile(*arrays,mode=mode))
                            else:
                                with patch('aks.grid_shared_packing._plan_loop',return_value=()):
                                    plans.append(fn[(65,1)].compile(*arrays,mode=mode))
                        self.assertIsNone(plans[0]._shared)
                        self.assertIsNotNone(plans[1]._shared)
                        scratch=[guarded_empty((p.workspace_bytes,),'u1') for p in plans]
                        calls=[stack.enter_context(p.prepare(*arrays,mode=mode,workspace=s.array))
                               for p,s in zip(plans,scratch)]
                        for turn in range(3):
                            if turn==1:arrays[0][:]*=-.5;arrays[1][:]*=.75
                            if turn==2:
                                arrays[1].reshape(-1)[:6]=[0.,-0.,np.inf,-np.inf,np.nan,np.finfo('f4').tiny]
                            arrays[2].fill(np.nan);calls[0]();expected=arrays[2].copy()
                            if turn<2:
                                np.testing.assert_allclose(expected,arrays[0]@logical(arrays[1],mode),
                                                           rtol=4e-5,atol=4e-6)
                            arrays[2].fill(np.nan);calls[1]()
                            np.testing.assert_array_equal(np.isnan(arrays[2]),np.isnan(expected))
                            finite=np.isfinite(expected)
                            np.testing.assert_array_equal(arrays[2].view('u4')[finite],expected.view('u4')[finite])
                            np.testing.assert_array_equal(arrays[2][~finite],expected[~finite])
                            for guard in (*guards,*scratch):guard.check()
                        path=plans[1].export(root/f'{backend}-{mode}')
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('recompiled replay')):
                            with FunctionBundle(path).load(pool=pool) as replay:
                                arrays[1][:]=rng.normal(0,.1,arrays[1].shape).astype('f4')
                                calls[0]();expected=arrays[2].copy();arrays[2].fill(np.nan)
                                replay(*arrays,mode=mode)
                                np.testing.assert_array_equal(arrays[2].view('u4'),expected.view('u4'))
                        with self.assertRaises(ValueError):
                            plans[1].prepare(*arrays,mode=mode,workspace=scratch[1].array[:-1])
                        with self.assertRaises(ValueError):
                            plans[1].prepare(arrays[0],arrays[1],arrays[0][:,:,:32],mode=mode)
