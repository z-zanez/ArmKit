"""Cache guarded expressions without evaluating their inactive powers eagerly."""
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, arange, for_loop, gather, input_tensor, select
from aks.region_reuse import shared_expressions
from aks.select_math import branch_plans, cloned_value

def without_guarded(*args,**kwargs):
    kwargs['guarded_values']=()
    return shared_expressions(*args,**kwargs)

def expression(x,mask):
    selected=select(mask>0,(x.abs()+.25)**1.25,0)
    total=selected.sum(0,keepdims=True)
    return x*.5+selected/(total+1)

def graph(shape,loop=False):
    x=input_tensor('x',shape)
    mask=input_tensor('mask',shape)
    if loop:
        count=input_tensor('count',(),'i32')
        value=for_loop(count,x,lambda i,state,gate:expression(state,gate),captures=(mask,))
    else:
        value=expression(x,mask)
    return Kernel('guarded_reuse',value)

class GuardedReuseTests(unittest.TestCase):
    def test_cost_model_counts_retained_producer_scans(self):
        from aks.indexed_reuse import indexed_update_values
        from aks.layout_work import expression_cost
        from aks.sve_reduction_group import reduction_groups
        x=input_tensor('x',(7,17))
        value=x.exp()
        total=value.sum(0,keepdims=True)
        flux=x*value
        shifted=gather(flux.reshape(119),arange(119)).reshape(7,17)
        kernel=Kernel('indexed_exp',(shifted+total,flux[0]))
        retained=indexed_update_values(kernel.nodes,16)
        groups=reduction_groups(kernel.nodes,retained)
        shared=shared_expressions(kernel.nodes,{},groups=groups,retained=retained)
        self.assertIn(value,shared)
        before=expression_cost(kernel.nodes,groups,(),{},retained=retained)
        after=expression_cost(kernel.nodes,groups,shared,{},retained=retained)
        self.assertEqual(dict(before[0]),{'exp':119})
        self.assertEqual(dict(after[0]),{'exp':119})
        self.assertGreater(dict(before[1])['exp'],dict(after[1]).get('exp',0))

    def test_retained_indexed_producer_is_a_complete_consumer(self):
        from aks.indexed_reuse import indexed_update_values
        from aks.region_reuse import shared_placements
        from aks.sve_reduction_group import reduction_groups
        x=input_tensor('x',(7,17));mask=input_tensor('mask',(7,17))
        value=select(mask>0,(x.abs()+.25)**1.25,0)
        total=value.sum(0,keepdims=True)
        flux=x*value
        shifted=gather(flux.reshape(119),arange(119)).reshape(7,17)
        kernel=Kernel('indexed_guard',(shifted+total,flux[0]))
        retained=indexed_update_values(kernel.nodes,16)
        self.assertIn(flux,retained)
        groups=reduction_groups(kernel.nodes,retained)
        shared=shared_expressions(kernel.nodes,{},groups=groups,
            guarded_values=branch_plans(kernel),retained=retained)
        self.assertIn(value,shared)
        placements=shared_placements(kernel.nodes,groups,shared,{},retained=retained)
        self.assertEqual(sum(value in v for v in placements.values()),1)

    def test_cache_fill_preserves_the_power_guard(self):
        from test_control_flow import walk
        from test_loop_invariants import program_for
        kernel=graph((7,17))
        current=program_for(kernel,'sve')
        with patch('aks.select_math.cloned_value',return_value=None):
            unguarded=program_for(kernel,'sve')
        def guards(program):
            return sum(n.op=='if_values' and any(v.op=='arm_pow' for v in walk(n.body))
                       for n in walk(program.body))
        self.assertGreater(guards(current),guards(unguarded))

    def test_guarded_whole_values_not_raw_power(self):
        kernel=graph((7,17))
        plans=branch_plans(kernel)
        selected=shared_expressions(kernel.nodes,{},guarded_values=plans,min_elements=16)
        self.assertEqual({n.op for n in selected},{'select'})
        self.assertFalse(shared_expressions(kernel.nodes,{},min_elements=16))
        node=next(iter(selected))
        driver=SimpleNamespace(_select_math_plans=plans)
        clone=replace(node)
        cloned_value(driver,clone,node)
        self.assertIs(driver._select_math_plans[clone],plans[node])
        other=select(node.args[0],node.args[2],node.args[1])
        cloned_value(driver,other,node)
        self.assertNotIn(other,driver._select_math_plans)

    def test_single_consumer_cheap_and_partial_reads(self):
        x=input_tensor('x',(7,17));mask=input_tensor('mask',(7,17))
        value=select(mask>0,(x.abs()+.25)**1.25,0)
        for kernel in (Kernel('one',value),Kernel('partial',(value.sum(0),value[0]))):
            plans=branch_plans(kernel)
            selected=shared_expressions(kernel.nodes,{},guarded_values=plans,min_elements=16)
            self.assertFalse(selected)
        cheap=select(mask>0,x+1,0)
        kernel=Kernel('cheap',(cheap.sum(0),cheap+1))
        self.assertFalse(shared_expressions(kernel.nodes,{},guarded_values=branch_plans(kernel)))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeGuardedReuseTests(unittest.TestCase):
    def test_indexed_frontier_in_recurrence(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'guarded-indexed')
        x=input_tensor('x',(7,17));mask=input_tensor('mask',(7,17))
        count=input_tensor('count',(),'i32')
        def advance(i,state,gate):
            selected=select(gate>0,(state.abs()+.25)**1.25,0)
            total=selected.sum(0,keepdims=True)
            flux=state*selected
            shifted=gather(flux.reshape(119),arange(119)-1,mask=arange(119)>0).reshape(7,17)
            return shifted/(total+1)+flux*.125
        kernel=Kernel('guarded_indexed',for_loop(count,x,advance,captures=(mask,)))
        data=dict(x=np.linspace(-1,1,119,dtype='f4').reshape(7,17)[:,::-1],
                  mask=np.zeros((7,17),'f4'),count=np.array(0,'i4'))
        for backend in ('c','llvm'):
            schedule=Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
            current=compiler.build(kernel,backend=backend,schedule=schedule)
            with patch('aks.region_reuse.shared_expressions',side_effect=without_guarded):
                previous=compiler.build(kernel,backend=backend,schedule=schedule)
            self.assertNotEqual(current.metadata['library_sha256'],previous.metadata['library_sha256'])
            output=guarded_empty((7,17),'f4')
            scratch=guarded_empty((current.workspace_bytes,),'u1')
            call=current.prepare(**data,outputs=(output.array,),workspace=scratch.array)
            for steps in (0,1,4):
                data['count'][...]=steps
                for pattern in ('none','all','mixed'):
                    data['mask'].fill(pattern!='none')
                    if pattern=='mixed':data['mask'][:,::2]=0
                    expected=previous(**data)[0]
                    for repeat in range(2):
                        np.testing.assert_array_equal(call()[0].view('u4'),expected.view('u4'))
                        output.check();scratch.check()

    def test_mixed_precision_observer_strided_outputs_and_export(self):
        import tempfile
        from aks import OperatorBundle
        from aks.bundle import export_bundle
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'guarded-mixed')
        x=input_tensor('x',(7,17));mask=input_tensor('mask',(7,17))
        shared=(x.cast('f64')*.125+2).cast('f32')
        value=select(mask>0,shared**1.25,0)
        kernel=Kernel('guarded_mixed',(value/(value.sum(0,keepdims=True)+1),shared))
        for backend in ('c','llvm'):
            schedule=replace(Schedule(**compiler.plan(kernel,backend=backend)['schedule']),output_layout='strided')
            current=compiler.build(kernel,backend=backend,schedule=schedule)
            with patch('aks.region_reuse.shared_expressions',side_effect=without_guarded):
                previous=compiler.build(kernel,backend=backend,schedule=schedule)
            data=dict(x=np.linspace(-1,2,119,dtype='f4').reshape(7,17)[:,::-1],mask=np.zeros((7,17),'f4'))
            backing=[np.full((7,37),-6543.5,'f4') for _ in range(2)]
            outputs=tuple(a[:,1:35:2][:,::-1] for a in backing)
            with tempfile.TemporaryDirectory() as folder:
                destination=Path(folder)/'bundle'
                export_bundle(current,destination)
                with patch('subprocess.run',side_effect=AssertionError('load recompiled')):
                    loaded=OperatorBundle(destination).load()
                for pattern in (0,1):
                    data['mask'].fill(pattern)
                    expected=previous(**data)
                    actual=loaded(**data,outputs=outputs)
                    for a,b in zip(actual,expected):np.testing.assert_array_equal(a.view('u4'),b.view('u4'))
                    for a in backing:
                        np.testing.assert_array_equal(a[:,::2],np.float32(-6543.5))
                        np.testing.assert_array_equal(a[:,35:],np.float32(-6543.5))

    def test_masks_regions_special_values_strides_and_workspace(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'guarded-reuse')
        for shape in ((7,17),(3,33),(36,65)):
            for loop in (False,True):
                kernel=graph(shape,loop)
                for backend in ('c','llvm'):
                    schedule=Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
                    self.assertEqual(schedule.matrix_engine,'sve')
                    candidate=compiler.build(kernel,backend=backend,schedule=schedule)
                    with patch('aks.region_reuse.shared_expressions',side_effect=without_guarded):
                        previous=compiler.build(kernel,backend=backend,schedule=schedule)
                    self.assertNotEqual(candidate.metadata['library_sha256'],previous.metadata['library_sha256'])
                    values=np.linspace(-1,2,np.prod(shape),dtype='f4').reshape(shape)
                    special=np.resize(np.array([-1.,0.,1e-38,1.,2.,np.inf,np.nan],'f4'),shape)
                    inputs=guarded_copy(values)
                    mask=np.zeros(shape,'f4')
                    data=dict(x=inputs.array[...,::-1],mask=mask)
                    if loop:data['count']=np.array(0,'i4')
                    output=guarded_empty(shape,'f4')
                    workspace=guarded_empty((candidate.workspace_bytes,),'u1')
                    call=candidate.prepare(**data,outputs=(output.array,),workspace=workspace.array)
                    for steps in ((0,1,4) if loop else (1,)):
                        if loop:data['count'][...]=steps
                        for pattern in ('none','all','mixed','special'):
                            inputs.array[:]=special if pattern=='special' else values
                            mask.fill(pattern!='none')
                            if pattern=='mixed':mask[:,::2]=0
                            expected=previous(**data)[0]
                            for repeat in range(2):
                                actual=call()[0]
                                np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
                                finite=~np.isnan(expected)
                                np.testing.assert_array_equal(actual[finite].view('u4'),expected[finite].view('u4'))
                                np.testing.assert_array_equal(inputs.array.view('u4'),
                                    (special if pattern=='special' else values).view('u4'))
                                for storage in (inputs,output,workspace):storage.check()
