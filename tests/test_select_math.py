import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, input_tensor, select
from aks.select_math import branch_plans
from aks.transforms import common_subexpressions


class SelectMathTests(unittest.TestCase):
    def test_private_costly_branches_and_shared_boundaries(self):
        x=input_tensor('x',(33,))
        c=input_tensor('c',(33,),'bool')
        expensive=x**1.25
        graph=common_subexpressions(Kernel('private_select',select(c,expensive+2,x)))
        self.assertEqual(len(branch_plans(graph)),1)
        graph=common_subexpressions(Kernel('shared_select',(select(c,expensive+2,x),expensive)))
        self.assertEqual(branch_plans(graph),{})
        graph=common_subexpressions(Kernel('cheap_select',select(c,x+2,x)))
        self.assertEqual(branch_plans(graph),{})

    def test_expensive_derived_values_keep_external_observers(self):
        x=input_tensor('x',(33,))
        c=input_tensor('c',(33,),'bool')
        shared=x.exp()
        private=shared**1.5
        graph=common_subexpressions(Kernel('mixed_select',(select(c,private,x),shared)))
        plans=branch_plans(graph)
        self.assertEqual(len(plans),1)
        owned,frontier=next(iter(plans.values()))[0]
        self.assertEqual(sum(n.op=='exp' for n in owned),0)
        self.assertEqual(sum(n.op=='exp' for n in frontier),1)

    def test_effects_reductions_and_cheap_branches_stay_eager(self):
        from aks.assertions import after,assertion
        from aks.ir import as_tensor
        x=input_tensor('x',(33,))
        c=input_tensor('c',(33,),'bool')
        token=assertion(as_tensor(0,'i32'),as_tensor(True,'bool'),'select','guard')
        for value in (after(token,x**1.25),x.sum().exp(),x.sqrt()+1,x.exp(),x**0,x**1,x**2):
            graph=Kernel('excluded_select',select(c,value,x))
            self.assertEqual(branch_plans(graph),{})


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeSelectMathTests(unittest.TestCase):
    def test_masks_shared_values_mixed_precision_and_replay(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'select-math')
        for shape in ((1,),(33,),(3,19)):
            x=input_tensor('x',shape)
            c=input_tensor('c',shape,'bool')
            shared=(x.cast('f64')*.125+1.0).cast('f32')
            value=select(c,(shared.abs()+.25)**1.25,x.exp())
            graph=Kernel('masked_shared',(value+shared,value*2,shared))
            for backend in ('c','llvm'):
                schedule=Schedule(**compiler.plan(graph,backend=backend)['schedule'])
                self.assertEqual(schedule.matrix_engine,'sve')
                candidate=compiler.build(graph,backend=backend,schedule=schedule)
                with patch('aks.select_math.lower',return_value=None):
                    previous=compiler.build(graph,backend=backend,schedule=schedule)
                self.assertNotEqual(candidate.library,previous.library)
                values=np.resize(np.array([0.,-0.,1.,-2.,87.,-104.,np.inf,-np.inf,np.nan],dtype='f4'),shape)
                guarded=guarded_copy(values[...,::-1])
                for pattern in ('none','all','mixed'):
                    mask=np.zeros(shape,dtype=bool) if pattern=='none' else np.ones(shape,dtype=bool)
                    if pattern=='mixed':mask.reshape(-1)[::2]=False
                    wanted=previous(x=guarded.array,c=mask)
                    storage=[guarded_empty(shape,'float32') for _ in graph.outputs]
                    call=candidate.prepare(x=guarded.array,c=mask,outputs=tuple(g.array for g in storage))
                    for repeat in range(2):
                        call()
                        for got,expected in zip(storage,wanted):
                            np.testing.assert_array_equal(np.isnan(got.array),np.isnan(expected))
                            finite=~np.isnan(expected)
                            np.testing.assert_array_equal(got.array[finite].view('u4'),expected[finite].view('u4'))
                            got.check()
                        guarded.check()

    def test_prefix_counts_and_strided_inputs(self):
        import ctypes as C
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'select-prefix')
        size=65
        x=input_tensor('x',(size,))
        mask=input_tensor('mask',(size,))
        graph=Kernel('select_prefix',select(mask>0,(x+2)**1.25,x))
        for backend in ('c','llvm'):
            schedule=Schedule(**compiler.plan(graph,backend=backend)['schedule'])
            self.assertEqual(schedule.matrix_engine,'sve')
            executable=compiler.build(graph,backend=backend,schedule=schedule)
            function=C.CDLL(str(executable.library)).aks_kernel_prefix
            ptr=C.POINTER(C.c_void_p)
            function.argtypes=[ptr,ptr,C.POINTER(C.c_int64),C.c_void_p,C.c_int64]
            function.restype=C.c_int
            with patch('aks.select_math.lower',return_value=None):
                previous=compiler.build(graph,backend=backend,schedule=schedule)
            data=guarded_copy(np.linspace(-.5,1,size,dtype='f4'))
            values=data.array[::-1]
            masks=np.ones(size,dtype='f4')
            result=guarded_empty((size,),'f4')
            call=executable.prepare(x=values,mask=masks,outputs=(result.array,))
            for pattern in ('none','all','mixed'):
                masks[:]=pattern!='none'
                if pattern=='mixed':masks[::2]=False
                wanted=previous(x=values,mask=masks)[0]
                for count in (0,1,7,16,17,64,65):
                    result.array.fill(-8765.5)
                    self.assertEqual(function(call._inputs,call._outputs,call._strides,call._workspace_pointer,count),0)
                    np.testing.assert_array_equal(result.array[:count].view('u4'),wanted[:count].view('u4'))
                    np.testing.assert_array_equal(result.array[count:],np.float32(-8765.5))
                    result.check();data.check()

    def test_jit_export_and_strided_output(self):
        import tempfile
        from dataclasses import replace
        from aks import jit,TensorType,OperatorBundle,Target
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'select-jit')
        def expression(x,mask):
            return (select(mask>0,(x+2)**1.25,x),)
        for backend in ('c','llvm'):
            with jit(expression,compiler=compiler,target=Target.host(),backend=backend) as function:
                artifact=function.compile_artifact(TensorType((3,19),'f32'),TensorType((3,19),'f32'))
                self.assertEqual(artifact.schedule.matrix_engine,'sve')
                with tempfile.TemporaryDirectory() as folder:
                    destination=Path(folder)/'bundle'
                    artifact.executable.export(destination)
                    with patch('subprocess.run',side_effect=AssertionError('export recompiled')):
                        binary=OperatorBundle(destination).load()
                    x=np.linspace(-.5,1,57,dtype='f4').reshape(3,19)[:,::-1]
                    mask=np.ones_like(x)
                    inputs={node.attr('name'):value for node,value in zip(binary.kernel.inputs,(x,mask))}
                    call=binary.prepare(**inputs)
                    expected=call()[0].copy()
                    np.testing.assert_array_equal(call()[0].view('u4'),expected.view('u4'))
            a=input_tensor('x',(3,19));b=input_tensor('mask',(3,19))
            graph=Kernel('strided_select',expression(a,b))
            schedule=replace(Schedule(**compiler.plan(graph,backend=backend)['schedule']),output_layout='strided')
            exe=compiler.build(graph,backend=backend,schedule=schedule)
            with patch('aks.select_math.lower',return_value=None):
                previous=compiler.build(graph,backend=backend,schedule=schedule)
            storage=np.full((3,40),-6543.5,dtype='f4')
            output=storage[:,1:39:2][:,::-1]
            for pattern in (0,1):
                mask.fill(pattern)
                wanted=previous(x=x,mask=mask)[0]
                got=exe(x=x,mask=mask,outputs=(output,))[0]
                np.testing.assert_array_equal(got.view('u4'),wanted.view('u4'))
                np.testing.assert_array_equal(storage[:,::2],np.float32(-6543.5))
                np.testing.assert_array_equal(storage[:,39:],np.float32(-6543.5))
