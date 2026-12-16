import os
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, arange, input_tensor, select, while_loop
from aks.control_flow import regions
from aks.ir import as_tensor
from aks.loop_condition_tiles import extrema
from aks.loop_body_tiles import _bind, split_while
from test_loop_body_tiles import body_graph


class ConditionTileTests(unittest.TestCase):
    def test_float_domain_is_inductive(self):
        state = input_tensor('state_0', (33,))
        one = arange(33).cast('f32')*0+1
        condition = Kernel('condition', state.max()>0)
        for value, accepted in (((state>0).cast('f32'), True),
                                (select(state>0, state, 0), True),
                                (state*0+state, True),
                                (state*2, False), (state+1, False), (state-1, False)):
            body = Kernel('body', (value,))
            self.assertEqual(bool(extrema(condition, body, (one,))), accepted)
        for value in (-0., -1., 2**25):
            initial = as_tensor(value,'f32').broadcast_to(33)
            self.assertFalse(extrema(condition, Kernel('body', ((state>0).cast('f32'),)), (initial,)))
        for initial in (as_tensor(0.,'f32')/0., as_tensor(1.,'f32')/0.):
            self.assertFalse(extrema(condition, Kernel('body', ((state>0).cast('f32'),)),
                                     (initial.broadcast_to(33),)))

    def test_mutual_proofs_reach_a_closed_set(self):
        a, b = (input_tensor('state_'+str(i), (33,)) for i in range(2))
        one = arange(33).cast('f32')*0+1
        condition = Kernel('condition', a.max()>0)
        self.assertFalse(extrema(condition, Kernel('body',(b, b*2)), (one,one)))
        self.assertTrue(extrema(condition, Kernel('body',(b, a)), (one,one)))

    def test_integer_extrema_and_unproven_reductions(self):
        state = input_tensor('state_0', (33,), 'i32')
        initial = input_tensor('initial', (33,), 'i32')
        body = Kernel('body', (state-1,))
        for op in ('min','max'):
            self.assertTrue(extrema(Kernel('cond',getattr(state,op)()>0),body,(initial,)))
        self.assertFalse(extrema(Kernel('cond',state.sum()>0),body,(initial,)))
        self.assertFalse(extrema(Kernel('cond',(state+1).max()>0),body,(initial,)))
        floating = input_tensor('state_0',(33,))
        self.assertFalse(extrema(Kernel('cond',floating.max()>0),
                         Kernel('body',((floating>0).cast('f32'),)),
                         (input_tensor('initial',(33,)),)))

    def test_global_condition_avoids_assembled_state(self):
        kernel = graph()
        node = next(n for n in kernel.nodes if n.op=='while_result')
        transformed = Kernel('transformed',split_while(node,16))
        nested = next(n for n in transformed.nodes if n.op=='while_result')
        condition = next(iter(regions(nested)))[1]
        self.assertFalse(any(n.op=='scatter' for n in condition.nodes))
        self.assertGreaterEqual(sum(n.op=='max' for n in condition.nodes),3)
        with patch('aks.loop_condition_tiles.extrema',return_value={}):
            preceding=Kernel('preceding',split_while(node,16))
        old_node=next(n for n in preceding.nodes if n.op=='while_result')
        old_condition=next(iter(regions(old_node)))[1]
        self.assertTrue(any(n.op=='scatter' for n in old_condition.nodes))


def graph(operation='max'):
    height,width=37,33
    q=input_tensor('q',(height,width))
    count=input_tensor('count',(width,),'i32')
    active=arange(width).cast('f32')*0+1
    template=body_graph(height,width)
    def advance(state,remaining,flag):
        value,next_count=_bind(template,dict(state_0=state,state_1=remaining))
        return value,next_count,(remaining>1).cast('f32')
    outputs=while_loop(lambda state,remaining,flag:getattr(flag,operation)()>0,
                       (q,count,active),advance)
    return Kernel('float_condition_'+operation,outputs)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeConditionTests(unittest.TestCase):
    def test_partial_columns_global_iterations_and_special_values(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'conditions')
        for operation in ('min','max'):
            kernel=graph(operation)
            for backend in ('c','llvm'):
                schedule=replace(Schedule(**compiler.plan(kernel,backend=backend)['schedule']),output_layout='strided')
                current=compiler.build(kernel,backend=backend,schedule=schedule)
                with patch('aks.loop_condition_tiles.extrema',return_value={}):
                    previous=compiler.build(kernel,backend=backend,schedule=schedule)
                q=np.linspace(-1,1,37*33,dtype='f4').reshape(37,33)[:,::-1]
                q[:,::5]=-0.
                count=np.arange(33,dtype='i4')%4
                outputs=[guarded_empty(n.shape,n.dtype.numpy_name) for n in kernel.outputs]
                workspace=guarded_empty((current.workspace_bytes,),'u1')
                call=current.prepare(q=q,count=count,outputs=tuple(g.array[...,::-1] for g in outputs),workspace=workspace.array)
                for mode in ('mixed','empty','special'):
                    count[:]=0 if mode=='empty' else np.arange(33,dtype='i4')%4
                    if mode=='special':q[:,::7]=np.nan
                    original=q.copy()
                    expected=previous(q=q,count=count)
                    for _ in range(2):
                        for a,b in zip(call(),expected):
                            if a.dtype.kind=='f':
                                np.testing.assert_array_equal(np.isnan(a),np.isnan(b))
                                valid=~np.isnan(b)
                                np.testing.assert_array_equal(a[valid].view('u4'),b[valid].view('u4'))
                            else:np.testing.assert_array_equal(a,b)
                        for guard in (*outputs,workspace):guard.check()
                        np.testing.assert_array_equal(q.view('u4'),original.view('u4'))


if __name__=='__main__':unittest.main()
