from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, for_loop, input_tensor, select
from aks.select_chains import plans


def graph(width, nested=False, observed=False, swapped=False):
    shape = width if isinstance(width, tuple) else (width,)
    x, y, d, e, fallback = (input_tensor(n, shape) for n in ('x', 'y', 'd', 'e', 'fallback'))
    gate = input_tensor('gate', shape, 'i32')
    left = (x / d) / e
    right = (y / (e if swapped else d)) / (d if swapped else e)
    value = select(gate > 0, left, right)
    if nested:
        clipped = select(left > 0, left, 0.)
        value = select(gate > 0, fallback + 2.*clipped,
                       select(gate < 0, right + fallback, fallback))
    return Kernel('select_chains', (value, left) if observed else value)


class ChainTests(unittest.TestCase):
    def test_multiple_matching_arms_form_one_pair(self):
        x, y, z, w, d, e, gate = (input_tensor(n, (33,))
                                 for n in ('x', 'y', 'z', 'w', 'd', 'e', 'gate'))
        for last in (z/d/e, select(gate < -1, z/d/e, w/d/e)):
            value = select(gate > 0, x/d/e, select(gate < 0, y/d/e, last))
            plan = plans(Kernel('multiple_matching_arms', value))[value]
            self.assertEqual(tuple(plan[3]), (0, 1))

    def test_order_and_external_observers(self):
        for nested in (False, True):
            kernel = graph(33, nested)
            self.assertIn(kernel.outputs[0], plans(kernel))
            kernel = graph(33, nested, observed=True)
            self.assertNotIn(kernel.outputs[0], plans(kernel))
            kernel = graph(33, nested, swapped=True)
            self.assertNotIn(kernel.outputs[0], plans(kernel))

    def test_condition_cannot_depend_on_shared_arithmetic(self):
        x, y, d, e = (input_tensor(n, (33,)) for n in ('x', 'y', 'd', 'e'))
        a, b = x/d/e, y/d/e
        kernel = Kernel('dependent_predicate', select(a > 0, a, b))
        self.assertNotIn(kernel.outputs[0], plans(kernel))

    def test_inner_independent_gate_keeps_divisions_conditional(self):
        x, y, d, e, gate, inner = (input_tensor(n, (33,))
                                  for n in ('x', 'y', 'd', 'e', 'gate', 'inner'))
        a, b = x/d/e, y/d/e
        kernel = Kernel('conditional_chain',
                        select(gate > 0, select(inner > 0, a, x), b))
        self.assertNotIn(kernel.outputs[0], plans(kernel))

    def test_shared_chain_is_not_duplicated_across_arms(self):
        x, d, e, gate = (input_tensor(n, (33,)) for n in ('x', 'd', 'e', 'gate'))
        a = x/d/e
        kernel = Kernel('already_shared_chain', select(gate > 0, a+1., a-1.))
        self.assertNotIn(kernel.outputs[0], plans(kernel))

    def test_chain_consumers_must_preserve_coordinates(self):
        x, y, d, e, gate = (input_tensor(n, (17, 17))
                            for n in ('x', 'y', 'd', 'e', 'gate'))
        a, b = x/d/e, y/d/e
        for transformed in (a.transpose(1, 0), a.sum(0).broadcast_to((17, 17))):
            kernel = Kernel('remapped_chain', select(gate > 0, transformed, b))
            self.assertNotIn(kernel.outputs[0], plans(kernel))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeChainTests(unittest.TestCase):
    def test_multiple_resident_matching_arms(self):
        from aks.runtime import Compiler
        from aks.select_chains import resident_preparation
        directory = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'multiple-chains'
        x, y = input_tensor('x', (33,)), input_tensor('y', (33,))
        gate = input_tensor('gate', (33,), 'i32')
        p, q = input_tensor('p', ()), input_tensor('q', ())
        for count in (3, 4):
            def body(i, a, b, gate, p, q):
                c, d = a+1., b+1.
                last = c/p/q if count == 3 else select(gate.eq(2), c/p/q, d/p/q)
                return select(gate.eq(0), a/p/q, select(gate.eq(1), b/p/q, last)), b*.5
            kernel = Kernel('multiple_resident_chains', for_loop(3, (x,y), body, captures=(gate,p,q)))
            for backend in ('c', 'llvm'):
                compiler = Compiler(cache_dir=directory)
                schedule = Schedule(**compiler.plan(kernel, backend=backend)['schedule'])
                with patch('aks.select_chains.lower', return_value=None):
                    old = Compiler(cache_dir=directory).build(kernel, backend=backend, schedule=schedule)
                admissions = []
                def trace(*args):
                    result = resident_preparation(*args)
                    admissions.append(result)
                    return result
                with patch('aks.select_chains.resident_preparation', side_effect=trace):
                    new = compiler.build(kernel, backend=backend, schedule=schedule)
                self.assertTrue(any(admissions), (count, backend, admissions))
                for mode in (0, 1, 2, 3, -1):
                    data = dict(x=np.linspace(-2., 2., 33, dtype='f4'),
                                y=np.linspace(2., -2., 33, dtype='f4'),
                                p=np.array(1.25, 'f4'), q=np.array(2.5, 'f4'),
                                gate=(np.arange(33, dtype='i4') % count if mode == -1
                                      else np.full(33, mode, dtype='i4')))
                    for actual, expected in zip(new(**data), old(**data)):
                        np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))

    def test_masks_special_values_strides_and_replay(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        directory = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'chains'
        for width in (17, 33, 65):
            for nested in (False, True):
                kernel = graph(width, nested)
                for backend in ('c', 'llvm'):
                    compiler = Compiler(cache_dir=directory)
                    schedule = replace(Schedule(**compiler.plan(kernel, backend=backend)['schedule']),
                                       output_layout='strided')
                    with patch('aks.select_chains.lower', return_value=None):
                        old = Compiler(cache_dir=directory).build(kernel, backend=backend, schedule=schedule)
                    new = compiler.build(kernel, backend=backend, schedule=schedule)
                    self.assertEqual(old.metadata['library_sha256'], new.metadata['library_sha256'])
                    data = {name: np.linspace(.25, 2.5, width, dtype='f4')[::-1]
                            for name in ('x', 'y', 'd', 'e', 'fallback') if name in {n.attr('name') for n in kernel.inputs}}
                    data['y'] = -data['x']
                    data['gate'] = np.zeros(width, 'i4')
                    output = guarded_empty((2*width,), 'f4')
                    output.array.fill(-789.)
                    scratch = guarded_empty((max(old.workspace_bytes, new.workspace_bytes),), 'u1')
                    calls = [exe.prepare(**data, outputs=(output.array[::2],), workspace=scratch.array)
                             for exe in (old, new)]
                    for special in (False, True):
                        if special:
                            data['x'][:8] = [0., -0., np.inf, -np.inf, np.nan, 1., -1., np.nextafter(np.float32(0),np.float32(1))]
                            data['d'][:8] = [1., -1., 2., np.inf, 2., 0., -0., 1.]
                        original = {n: a.copy() for n, a in data.items()}
                        for mode in (0, 1, -1, 2, 0):
                            data['gate'][:] = np.resize(np.array([-1, 0, 1], 'i4'), width) if mode == 2 else mode
                            original['gate'][:] = data['gate']
                            for _ in range(2):
                                wanted = calls[0]()[0].copy()
                                got = calls[1]()[0]
                                np.testing.assert_array_equal(np.isnan(got), np.isnan(wanted))
                                valid = ~np.isnan(wanted)
                                np.testing.assert_array_equal(got[valid].view('u4'), wanted[valid].view('u4'))
                                np.testing.assert_array_equal(output.array[1::2], np.float32(-789))
                                for n, a in data.items():
                                    np.testing.assert_array_equal(a.view('u4'), original[n].view('u4'))
                                output.check(); scratch.check()
                    print('SELECT_CHAIN_NATIVE_PASS', width, nested, backend, flush=True)

    def test_resident_special_values_and_private_masks(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        from aks.select_chains import resident_preparation
        directory=Path(os.environ['AKS_TEST_ARTIFACTS'])/'resident-specials'
        for shape in ((17,),(3,33)):
            x,y=input_tensor('x',shape),input_tensor('y',shape)
            gate=input_tensor('gate',shape,'i32')
            d,e=input_tensor('d',()),input_tensor('e',())
            for nested in (False,True):
                def body(i,a,b,g,d,e):
                    left,right=a/d/e,b/d/e
                    result=(select(g>0,2.*select(left>0,left,0.),select(g<0,right,b))
                            if nested else select(g>0,left,right))
                    return result,b*.5
                kernel=Kernel('resident_specials',for_loop(3,(x,y),body,captures=(gate,d,e)))
                for backend in ('c','llvm'):
                    compiler=Compiler(cache_dir=directory)
                    schedule=replace(Schedule(**compiler.plan(kernel,backend=backend)['schedule']),output_layout='strided')
                    with patch('aks.select_chains.lower',return_value=None):
                        old=Compiler(cache_dir=directory).build(kernel,backend=backend,schedule=schedule)
                    admissions=[]
                    def trace(*args):
                        result=resident_preparation(*args);admissions.append(result);return result
                    with patch('aks.select_chains.resident_preparation',side_effect=trace):
                        new=compiler.build(kernel,backend=backend,schedule=schedule)
                    self.assertTrue(any(admissions))
                    raw=np.resize(np.array([0.,-0.,np.inf,-np.inf,np.nan,1.,-1.,np.nextafter(np.float32(0),np.float32(1))],'f4'),shape)
                    inputs=dict(x=raw[...,::-1],y=-raw,gate=np.zeros(shape,'i4'),d=np.array(1.25,'f4'),e=np.array(-1.,'f4'))
                    outputs=[guarded_empty((*shape[:-1],2*shape[-1]),'f4') for _ in kernel.outputs]
                    for out in outputs:out.array.fill(-731.)
                    scratch=guarded_empty((max(old.workspace_bytes,new.workspace_bytes),),'u1')
                    calls=[exe.prepare(**inputs,outputs=tuple(out.array[...,::2] for out in outputs),workspace=scratch.array)
                           for exe in (old,new)]
                    for mode in (0,1,-1,2,0):
                        inputs['gate'][:]=np.resize(np.array([-1,0,1],'i4'),shape) if mode==2 else mode
                        before={name:value.copy() for name,value in inputs.items()}
                        for _ in range(2):
                            wanted=[a.copy() for a in calls[0]()]
                            for actual,expected in zip(calls[1](),wanted):
                                np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
                                valid=~np.isnan(expected)
                                np.testing.assert_array_equal(actual[valid].view('u4'),expected[valid].view('u4'))
                            for name,value in inputs.items():np.testing.assert_array_equal(value.view('u4'),before[name].view('u4'))
                            for out in outputs:
                                np.testing.assert_array_equal(out.array[...,1::2],-731.)
                                out.check()
                            scratch.check()
