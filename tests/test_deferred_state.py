"""Fuse next-state outputs while retaining simultaneous recurrence semantics."""
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, for_loop, input_tensor, while_loop
from aks.loop_state import deferred_state_groups


def updates(q,a,b):
    shared = (a+b)/(1+(a*a+b*b).sqrt()) + (a-b)/(2+(a*b).abs())
    total = q.sum(0, order='ordered')
    return q*.9+a*.01+b*.02, shared*.1+total*.001, shared*.2+total*.002+b*.5


def graph(shape=(7,33),counted=True):
    x = input_tensor('x',shape)
    a,b = (input_tensor(name,shape[1:]) for name in ('a','b'))
    count = input_tensor('count',(),'i32')
    if counted:
        value = for_loop(count,(x,a,b),lambda i,q,a,b:updates(q,a,b))
    else:
        value = while_loop(lambda i,q,a,b,end:i<end,(count*0,x,a,b),
            lambda i,q,a,b,end:(i+1,*updates(q,a,b)),captures=(count,))[1:]
    return Kernel('deferred_state',value)


class DeferredStateTests(unittest.TestCase):
    def test_aliases_inplace_and_effects_are_boundaries(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        x = input_tensor('x',(7,33))
        a,b = (input_tensor(name,(33,)) for name in ('a','b'))
        values = updates(x,a,b)
        following = tuple(input_tensor('next_'+str(i),n.shape,n.dtype) for i,n in enumerate(values))
        storage = {n:(i*4096,'f32') for i,n in enumerate((*following,x,a,b,values[0].args[0]))}
        # Completed reductions are stable leaves at the update frontier.
        for n in Kernel('values',values).nodes:
            if n.op == 'sum': storage[n] = (65536,'f32')
        region = SimpleNamespace(outputs=values)
        self.assertEqual(deferred_state_groups(region,(0,1,2),following,set(),storage),((1,2),))
        self.assertFalse(deferred_state_groups(region,(0,1,2),following,{1},storage))
        duplicate = dict(storage); duplicate[following[2]] = duplicate[following[1]]
        self.assertFalse(deferred_state_groups(region,(0,1,2),following,set(),duplicate))
        reading_destination = dict(storage); reading_destination[a] = storage[following[1]]
        self.assertFalse(deferred_state_groups(region,(0,1,2),following,set(),reading_destination))
        token = assertion(as_tensor(0,'i32'),as_tensor(True,'bool'),'bound','deferred')
        effectful = SimpleNamespace(outputs=(values[0],after(token,values[1]),values[2]))
        self.assertFalse(deferred_state_groups(effectful,(0,1,2),following,set(),storage))

    def test_fewer_state_traversals_with_both_rotation_modes(self):
        from aks.arm import lower_sve
        from test_auto_schedule import TARGET
        from test_control_flow import walk
        for counted in (False,True):
            for rotate in (False,True):
                kernel = graph(counted=counted)
                schedule = Schedule(matrix_engine='sve',tile=(1,16,1),state_rotation=rotate,workspace_reuse=True)
                current = lower_sve(kernel,schedule,TARGET)
                with patch('aks.loop_state.deferred_state_groups',return_value=()):
                    previous = lower_sve(kernel,schedule,TARGET)
                loops = lambda p:sum(i.op=='for' for i in walk(p.body))
                self.assertLess(loops(current),loops(previous))
                self.assertLessEqual(current.workspace_bytes,previous.workspace_bytes)

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
    def test_native_rotating_states_strides_guards_and_export(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])
        compiler = Compiler(cache_dir=root/'cache')
        for shape,counted in (((7,17),True),((7,33),False),((3,1,33),True)):
            kernel = graph(shape,counted)
            for backend in ('c','llvm'):
                planned = Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
                self.assertEqual(planned.matrix_engine,'sve')
                for rotate in (False,True):
                    schedule = replace(planned,state_rotation=rotate,workspace_reuse=True)
                    current = compiler.build(kernel,backend=backend,schedule=schedule)
                    with patch('aks.loop_state.deferred_state_groups',return_value=()):
                        previous = compiler.build(kernel,backend=backend,schedule=schedule)
                    self.assertNotEqual(current.metadata['library_sha256'],previous.metadata['library_sha256'])
                    data = {n.attr('name'):np.linspace(-.2,.4,np.prod(n.shape),dtype='f4').reshape(n.shape)[...,::-1]
                            for n in kernel.inputs if n.attr('name')!='count'}
                    data['count'] = np.array(0,'i4')
                    outputs = [guarded_empty(n.shape,'f4') for n in kernel.outputs]
                    workspace = guarded_empty((current.workspace_bytes,),'u1')
                    call = current.prepare(**data,outputs=tuple(n.array for n in outputs),workspace=workspace.array)
                    for steps in (0,1,2,5,0):
                        data['count'][...] = steps
                        expected = previous(**data)
                        for _ in range(2):
                            for a,b in zip(call(),expected):
                                np.testing.assert_array_equal(a.view('u4'),b.view('u4'))
                            for guard in (*outputs,workspace):guard.check()
                    path = root/f'bundle-{shape}-{backend}-{rotate}'
                    export_bundle(current,path)
                    with patch('subprocess.run',side_effect=AssertionError('unexpected compilation')):
                        loaded = OperatorBundle(path).load()
                    data['count'][...] = 3
                    for a,b in zip(loaded(**data),previous(**data)):
                        np.testing.assert_array_equal(a.view('u4'),b.view('u4'))
