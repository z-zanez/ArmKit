"""Predicate costly pure arithmetic while retaining shared dependencies."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, input_tensor, select
from aks.select_math import branch_plans, expensive
from aks.transforms import common_subexpressions


def original_cost(owned, shape):
    return any(expensive(n) for n in owned)


def graph(shape, reduced=False):
    x,y,z,mask = (input_tensor(n,shape) for n in ('x','y','z','mask'))
    scale = z.abs().max(0)+1 if reduced else z+4
    value = x/(y+3)/scale
    return Kernel('guarded_divisions',select(mask>0,value,x))


class ArithmeticGuardTests(unittest.TestCase):
    def test_cost_and_shared_ownership(self):
        x,y,z,mask = (input_tensor(n,(33,)) for n in ('x','y','z','mask'))
        value = x/(y+3)/(z+4)
        self.assertEqual(len(branch_plans(Kernel('costly',select(mask>0,value,x)))),1)
        self.assertEqual(branch_plans(Kernel('cheap',select(mask>0,x/(y+3),x))),{})
        shared = common_subexpressions(Kernel('observed',(select(mask>0,value,x),value)))
        self.assertEqual(branch_plans(shared),{})

    def test_reduction_ownership_preserves_shared_frontiers(self):
        kernel = common_subexpressions(graph((7,33),True))
        plans = branch_plans(kernel)
        self.assertEqual(len(plans),1)
        owned,frontier = next(iter(plans.values()))[0]
        self.assertFalse(any(n.op in {'sum','min','max'} for n in owned))
        self.assertFalse(any(n.op=='max' for n in Kernel('private',frontier).nodes))
        reduction = next(node for node in kernel.nodes if node.op == 'max')
        scale = next(node for node in kernel.nodes if node.op == 'add' and reduction in node.args)
        shared = Kernel('shared', (kernel.outputs[0], scale))
        plans = branch_plans(shared)
        self.assertEqual(len(plans), 1)
        owned,frontier = next(iter(plans.values()))[0]
        self.assertNotIn(reduction, owned)
        self.assertTrue(any(n.op=='max' for n in Kernel('frontier',frontier).nodes))

    def test_effectful_reduction_stays_eager(self):
        from aks.assertions import after,assertion
        from aks.ir import as_tensor
        x,y = input_tensor('x',(7,33)),input_tensor('y',(7,33))
        token = assertion(as_tensor(0,'i32'),as_tensor(True,'bool'),'guard','effect')
        scale = after(token,y).max(0)+1
        self.assertEqual(branch_plans(Kernel('effect',select(x>0,x/(y+3)/scale,x))),{})


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeArithmeticGuardTests(unittest.TestCase):
    def test_native_inplace_and_compiler_free_export(self):
        import tempfile
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'arithmetic-deployment')
        shape=(7,33)
        kernel=graph(shape)
        initial=np.linspace(-2,2,np.prod(shape),dtype='f4').reshape(shape)
        for backend in ('c','llvm'):
            schedule=Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
            candidate=compiler.build(kernel,backend=backend,schedule=schedule)
            with patch('aks.select_math.costly',side_effect=original_cost):
                previous=compiler.build(kernel,backend=backend,schedule=schedule)
            native=candidate.native(compiler)
            with tempfile.TemporaryDirectory() as folder:
                destination=Path(folder)/'bundle'
                export_bundle(candidate,destination)
                with patch('subprocess.run',side_effect=AssertionError('reload recompiled')):
                    loaded=OperatorBundle(destination).load()
                for pattern in (0,1,2):
                    arrays=dict(x=initial.copy(),y=initial*.125,z=initial*.25,
                                mask=np.full(shape,pattern!=0,'f4'))
                    if pattern==2:arrays['mask'][:,::2]=0
                    wanted=previous(**arrays)[0]
                    native.prepare(**arrays,outputs=(arrays['x'],))()
                    np.testing.assert_array_equal(arrays['x'].view('u4'),wanted.view('u4'))
                    arrays['x']=initial.copy()
                    with patch('subprocess.run',side_effect=AssertionError('replay recompiled')):
                        actual=loaded(**arrays)[0]
                    np.testing.assert_array_equal(actual.view('u4'),wanted.view('u4'))

    def test_prefix_masks_and_strided_inputs(self):
        import ctypes as C
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'arithmetic-prefix')
        shape=(231,)
        kernel=graph(shape)
        base=np.linspace(.1,2,np.prod(shape),dtype='f4').reshape(shape)
        for backend in ('c','llvm'):
            schedule=Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
            candidate=compiler.build(kernel,backend=backend,schedule=schedule)
            with patch('aks.select_math.costly',side_effect=original_cost):
                previous=compiler.build(kernel,backend=backend,schedule=schedule)
            prefix=C.CDLL(str(candidate.library)).aks_kernel_prefix
            pointer=C.POINTER(C.c_void_p)
            prefix.argtypes=[pointer,pointer,C.POINTER(C.c_int64),C.c_void_p,C.c_int64]
            prefix.restype=C.c_int
            for reverse in (False,True):
                arrays=dict(x=base[::-1] if reverse else base,y=base+.2,z=base+.3,
                            mask=np.ones(shape,'f4'))
                arrays['mask'][::3]=0
                output=guarded_empty(shape,'f4')
                scratch=guarded_empty((candidate.workspace_bytes,),'u1')
                call=candidate.prepare(**arrays,outputs=(output.array,),workspace=scratch.array)
                wanted=previous(**arrays)[0].reshape(-1)
                for count in (0,1,16,17,230,231):
                    output.array.fill(-9987.5)
                    self.assertEqual(prefix(call._inputs,call._outputs,call._strides,
                                            call._workspace_pointer,count),0)
                    actual=output.array.reshape(-1)
                    np.testing.assert_array_equal(actual[:count].view('u4'),wanted[:count].view('u4'))
                    np.testing.assert_array_equal(actual[count:],np.float32(-9987.5))
                    output.check();scratch.check()

    def test_contiguous_coalescing_scalar_capture_and_strided_fallback(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'linear-arithmetic')
        shape=(7,33)
        x,y,mask=(input_tensor(name,shape) for name in ('x','y','mask'))
        scale=input_tensor('scale',())
        kernel=Kernel('linear_guard',select(mask>0,x/(y+3)/(scale+1),x))
        values=np.resize(np.array([0.,-0.,1.,-3.,np.inf,-np.inf,np.nan],'f4'),shape)
        for backend in ('c','llvm'):
            schedule=Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
            candidate=compiler.build(kernel,backend=backend,schedule=schedule)
            with patch('aks.select_math.costly',side_effect=original_cost):
                previous=compiler.build(kernel,backend=backend,schedule=schedule)
            self.assertNotEqual(candidate.metadata['library_sha256'],previous.metadata['library_sha256'])
            for reverse in (False,True):
                arrays=dict(x=values[:,::-1] if reverse else values,
                    y=np.roll(values,1,axis=1),scale=np.array(.5,'f4'),mask=np.zeros(shape,'f4'))
                result=guarded_empty(shape,'f4')
                scratch=guarded_empty((candidate.workspace_bytes,),'u1')
                call=candidate.prepare(**arrays,outputs=(result.array,),workspace=scratch.array)
                for mode in (0,1,2):
                    arrays['mask'].fill(mode!=0)
                    if mode==2:arrays['mask'][:,::2]=0
                    wanted=previous(**arrays)[0]
                    for _ in range(2):
                        actual=call()[0]
                        np.testing.assert_array_equal(np.isnan(actual),np.isnan(wanted))
                        valid=~np.isnan(wanted)
                        np.testing.assert_array_equal(actual[valid].view('u4'),wanted[valid].view('u4'))
                        result.check();scratch.check()

    def test_masks_special_values_strides_and_replay(self):
        from dataclasses import replace
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'arithmetic')
        for shape,reduced in (((7,33),False),((36,16),True)):
            kernel = graph(shape,reduced)
            samples = np.resize(np.array([0.,-0.,1.,-2.,-3.,-4.,np.inf,-np.inf,np.nan],'f4'),shape)
            arrays = dict(x=samples[:,::-1],y=np.roll(samples,1,axis=1)[:,::-1],
                          z=np.roll(samples,2,axis=1)[:,::-1],mask=np.zeros(shape,'f4'))
            for backend in ('c','llvm'):
                schedule = replace(Schedule(**compiler.plan(kernel,backend=backend)['schedule']),
                                   output_layout='strided')
                self.assertEqual(schedule.matrix_engine,'sve')
                current = compiler.build(kernel,backend=backend,schedule=schedule)
                with patch('aks.select_math.costly',side_effect=original_cost):
                    previous = compiler.build(kernel,backend=backend,schedule=schedule)
                self.assertNotEqual(current.metadata['library_sha256'],previous.metadata['library_sha256'])
                output = guarded_empty((shape[0],2*shape[1]),'f4')
                output.array.fill(-1234.5)
                view = output.array[:,::2][:,::-1]
                scratch = guarded_empty((current.workspace_bytes,),'u1')
                call = current.prepare(**arrays,outputs=(view,),workspace=scratch.array)
                for pattern in ('none','all','mixed'):
                    arrays['mask'].fill(pattern!='none')
                    if pattern=='mixed': arrays['mask'][:,::2]=0
                    wanted = previous(**arrays)[0]
                    for _ in range(2):
                        actual = call()[0]
                        np.testing.assert_array_equal(np.isnan(actual),np.isnan(wanted))
                        valid = ~np.isnan(wanted)
                        np.testing.assert_array_equal(actual[valid].view('u4'),wanted[valid].view('u4'))
                        np.testing.assert_array_equal(output.array[:,1::2],np.float32(-1234.5))
                        output.check(); scratch.check()
