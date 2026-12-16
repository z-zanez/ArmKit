import os
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel,Schedule,arange,gather,input_tensor,select,while_loop
from aks.control_flow import regions
from aks.interpreter import interpret
from aks.loop_body_tiles import ColumnSlice,body_tiles,_assemble,_bind


def tiled_body(region,lanes):
    plan=body_tiles(region,lanes)
    if plan is None:
        return region
    bounds=tuple((rewrite.start,rewrite.stop) for rewrite,_ in plan)
    outputs=tuple(_assemble(node.shape,node.dtype,[values[i] for _,values in plan],bounds)
                  for i,node in enumerate(region.outputs))
    return Kernel('projected_body',outputs)


def body_graph(height=37,width=33):
    q=input_tensor('state_0',(height,width))
    steps=input_tensor('state_1',(width,),'i32')
    level=arange(height).reshape(height,1)
    column=arange(width)
    value=(q.abs()+.5)**.75
    total=value.sum(0,True,order='ordered')
    adjacent=gather(value.reshape(height*width),(level+1)*width+column,mask=level<height-1)
    updated=select(steps>0,value+adjacent/(total+1),q+0)
    return Kernel('tile_body',(updated,steps-1))


class BodyTileTests(unittest.TestCase):
    def test_column_projection_and_guards(self):
        for height,width in ((37,33),(39,19),(45,49)):
            original=body_graph(height,width)
            tiled=tiled_body(original,16)
            self.assertIsNot(tiled,original)
            inputs=dict(state_0=np.linspace(-1,1,height*width,dtype='f4').reshape(height,width),
                        state_1=(np.arange(width,dtype='i4')%4)-1)
            for a,b in zip(interpret(original,inputs),interpret(tiled,inputs)):
                np.testing.assert_array_equal(a.view('u4'),b.view('u4'))
        for width in (16,32,40,80):
            original=body_graph(37,width)
            self.assertIs(tiled_body(original,16),original)

    def test_cross_column_and_wrapping_indices_rejected(self):
        matrix=input_tensor('x',(37,33))
        row=arange(37).reshape(37,1)
        column=arange(33)
        for index in (row*33+(column+1), (row+2**28)*33+column):
            value=gather(matrix.reshape(37*33),index)
            with self.assertRaises(NotImplementedError):ColumnSlice(0,16).part(value,1)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm node')
class NativeBodyTileTests(unittest.TestCase):
    def test_shared_exit_counts_and_signed_zero(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        template=body_graph()
        q=input_tensor('q',(37,33));steps=input_tensor('steps',(33,),'i32')
        weights=input_tensor('weights',(37,33))
        def advance(state,count,weight):return _bind(template,dict(state_0=state*weight,state_1=count))
        kernel=Kernel('shared_exit',while_loop(lambda state,count,weight:count.max()>0,(q,steps),advance,captures=(weights,)))
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'bodies')
        for backend in ('c','llvm'):
            schedule=Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
            schedule=replace(schedule,output_layout='strided')
            current=compiler.build(kernel,backend=backend,schedule=schedule)
            with patch('aks.loop_body_tiles.split_while',return_value=None):
                previous=compiler.build(kernel,backend=backend,schedule=schedule)
            self.assertNotEqual(current.metadata['library_sha256'],previous.metadata['library_sha256'])
            raw=np.linspace(-1,1,37*33,dtype='f4').reshape(37,33)
            raw[:,::5]=-0.
            counts=np.arange(33,dtype='i4')%4
            weight=np.linspace(.5,1.5,37*33,dtype='f4').reshape(37,33)[:,::-1]
            scratch=guarded_empty((current.workspace_bytes,),'u1')
            outputs=[guarded_empty((*n.shape[:-1],n.shape[-1]*2),n.dtype.numpy_name) for n in kernel.outputs]
            for guard in outputs:
                guard.array.fill(12345)
            call=current.prepare(q=raw[:,::-1],steps=counts,weights=weight,
                                 outputs=tuple(g.array[...,::2] for g in outputs),workspace=scratch.array)
            for mode in ('mixed','none','special'):
                counts[:]=np.arange(33,dtype='i4')%4 if mode!='none' else 0
                if mode=='special':raw.flat[1::17]=np.nan
                before=raw.copy()
                expected=previous(q=raw[:,::-1],steps=counts,weights=weight)
                for _ in range(2):
                    for a,b in zip(call(),expected):
                        if a.dtype.kind=='f':
                            np.testing.assert_array_equal(np.isnan(a),np.isnan(b))
                            valid=~np.isnan(b)
                            np.testing.assert_array_equal(a[valid].view('u4'),b[valid].view('u4'))
                        else:np.testing.assert_array_equal(a,b)
                    np.testing.assert_array_equal(raw.view('u4'),before.view('u4'))
                    scratch.check()
                    for guard in outputs:
                        guard.check()
                        np.testing.assert_array_equal(guard.array[...,1::2],12345)
