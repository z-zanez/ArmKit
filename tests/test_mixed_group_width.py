"""Small independent domains cannot veto profitable bulk-loop expansion."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor, select
from aks.ir import as_tensor
from aks.affine_vector_width import select_schedule


def mixed_groups(rows, columns, edge_columns):
    x = input_tensor('x', (rows, columns+5))
    old = input_tensor('old', (rows, columns+1))
    velocity = input_tensor('velocity', (rows, columns))
    a,b,c,d,e,f = (x[:, offset:offset+columns] for offset in range(6))
    sign = select(velocity.bitcast('i32') < 0, as_tensor(-1., 'f32'), 1.)
    low = velocity*(.5*(1.+sign)*old[:,:columns]+.5*(1.-sign)*old[:,1:])
    high = velocity*(.7*(c+d)-.13*(b+e)+.02*(a+f)
                     - sign*.02*((f-a)-5.*(e-b)+10.*(d-c)))-low
    edge = input_tensor('edge', (4, edge_columns+1, 1))
    boundary = edge[:,1:,:]*2.-edge[:,:-1,:]
    return Kernel('mixed_output_domains', (high,low,boundary))


class MixedGroupWidthTests(unittest.TestCase):
    def test_small_boundary_is_charged_against_bulk_savings(self):
        for bits in (128,256,512,1024,2048):
            lanes = bits//32
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = select_schedule(mixed_groups(128,2*lanes-1,3*lanes-1),target)
            self.assertIsNotNone(schedule)
            self.assertEqual(schedule.tile,(1,2*lanes,1))

    def test_long_boundary_and_long_bulk_keep_compact_traversal(self):
        target = Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        for shape in ((128,31,129),(128,129,31),(2,31,47)):
            self.assertIsNone(select_schedule(mixed_groups(*shape),target))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm worker')
class NativeMixedGroupWidthTests(unittest.TestCase):
    def test_normal_entry_layouts_special_values_and_guards(self):
        from dataclasses import replace
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'mixed-groups')
        values = np.array([0.,-0.,1.,-1.,np.inf,-np.inf,np.nan,1.e-38,-1.e-38],dtype='f4')
        for backend in ('c','llvm'):
            kernel = mixed_groups(128,31,47)
            plan = compiler.plan(kernel,backend=backend,target=Target.host())
            self.assertEqual(plan['schedule']['tile'],[1,32,1])
            old = compiler.build(kernel,backend=backend,schedule=Schedule(matrix_engine='sve',tile=(1,16,1),output_layout='strided'))
            new = compiler.build(kernel,backend=backend,schedule=replace(Schedule(**plan['schedule']),output_layout='strided'))
            self.assertEqual(new.workspace_bytes,0)
            for layout in ('plain','reverse','padded'):
                inputs={}
                for node in kernel.inputs:
                    source=np.resize(values,np.prod(node.shape)).reshape(node.shape)
                    if layout=='reverse':source=source[::-1]
                    elif layout=='padded':source=np.ascontiguousarray(source.swapaxes(0,1)).swapaxes(0,1)
                    inputs[node.attr('name')]=source
                before={n:v.view('u4').copy() for n,v in inputs.items()}
                expected=[np.empty(n.shape,dtype='f4') for n in kernel.outputs]
                destinations=[destination(n.shape,'f4',layout) for n in kernel.outputs]
                prior=old.prepare(**inputs,outputs=expected)
                call=new.prepare(**inputs,outputs=[d[1] for d in destinations])
                for _ in range(2):
                    prior();call()
                    for (storage,actual,touched),wanted in zip(destinations,expected):
                        np.testing.assert_array_equal(actual.view('u4'),wanted.view('u4'))
                        np.testing.assert_array_equal(storage[~touched],93)
                for n,v in inputs.items():np.testing.assert_array_equal(v.view('u4'),before[n])
