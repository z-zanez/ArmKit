"""Producer stores and column reductions share work without changing sum order."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.sve_affine_reads import eligible
from aks.sve_producer_reduction import plan


def graph(shape=(7,33), axis=0, keepdims=False, operation='sum'):
    x = input_tensor('x', shape)
    weight_shape = tuple(size if i==axis else 1 for i, size in enumerate(shape))
    weights = input_tensor('w', weight_shape)
    value = (x*x+1).sqrt()
    weighted = value*weights
    total = (weighted.sum(axis, keepdims, order='ordered') if operation=='sum'
             else getattr(weighted, operation)(axis, keepdims))
    return Kernel('producer_reduction', (value, total))


class ProducerReductionTests(unittest.TestCase):
    def test_ordered_independent_axes_and_kept_dimensions(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        for shape, axis in (((7,33),0), ((3,7,33),0), ((3,7,33),1)):
            for keepdims in (False, True):
                kernel = graph(shape,axis,keepdims)
                self.assertIsNotNone(plan(kernel))
                schedule = Schedule(matrix_engine='sve',tile=(1,16,1),output_layout='strided')
                self.assertTrue(eligible(kernel,schedule))
                program = lower_sve(kernel,schedule,target)
                self.assertEqual(program.workspace_bytes,0)
                self.assertFalse(program.preparations)

    def test_nonterminal_reduction_and_same_coordinates_required(self):
        for shape, axis in (((3,33),1), ((0,33),0), ((3,1),0)):
            self.assertIsNone(plan(graph(shape,axis)))
        x = input_tensor('x',(17,17))
        y = x*x+1
        self.assertIsNone(plan(Kernel('transposed_producer',(y,y.transpose(1,0).sum(0,order='ordered')))))
        self.assertIsNone(plan(Kernel('two_statistics',(y,y.sum(0,order='ordered'),y.max(0)))))

    def test_two_producers_and_any_output_order(self):
        x = input_tensor('x',(7,33))
        a,b=x*x,x+1
        kernel=Kernel('two_producers',((a+b).sum(0,order='ordered'),b,a))
        selection=plan(kernel)
        self.assertIsNotNone(selection)
        self.assertEqual(selection.reduction_output,0)
        self.assertEqual(tuple(i for i,_ in selection.producers),(1,2))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeProducerReductionTests(unittest.TestCase):
    def test_half_inputs_and_exceptional_extrema(self):
        from contextlib import nullcontext
        from unittest.mock import patch
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'producer-special')
        for storage in ('f16','f32'):
            x=input_tensor('x',(5,17),storage)
            value=x.cast('f32')+1 if storage=='f16' else x+0.
            kinds=('sum',) if storage=='f16' else ('min','max')
            raw=np.linspace(-3,3,85,dtype='f2' if storage=='f16' else 'f4').reshape(5,17)
            if storage=='f32':
                raw[0,:5]=[np.nan,np.inf,-np.inf,-0.,0.]
            for kind in kinds:
                total=value.sum(0,order='ordered') if kind=='sum' else getattr(value,kind)(0)
                kernel=Kernel('producer_special_'+kind,(value,total))
                for backend in ('c','llvm'):
                    values=[]
                    for previous in (True,False):
                        with patch('aks.sve_producer_reduction.plan',return_value=None) if previous else nullcontext():
                            planned=compiler.plan(kernel,backend=backend,target=Target.host())
                            exe=compiler.build(kernel,backend=backend,schedule=Schedule(**planned['schedule']))
                        values.append(exe(x=raw))
                    for got,want in zip(values[1],values[0]):
                        np.testing.assert_array_equal(np.isnan(got),np.isnan(want))
                        keep=~np.isnan(want)
                        np.testing.assert_array_equal(got[keep].view('uint32'),want[keep].view('uint32'))

    def test_types_views_masks_and_zero_scratch(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'producer')
        for shape,axis,keep,operation in (((7,33),0,False,'sum'),((3,7,19),1,True,'sum'),
                                          ((3,7,19),0,False,'min'),((3,7,19),1,False,'max')):
            kernel=graph(shape,axis,keep,operation)
            raw=np.random.default_rng(20).normal(size=shape).astype('f4')
            weight_shape=tuple(size if i==axis else 1 for i,size in enumerate(shape))
            weights=np.linspace(-1,1,np.prod(weight_shape),dtype='f4').reshape(weight_shape)
            for backend in ('c','llvm'):
                planned=compiler.plan(kernel,backend=backend,target=Target.host())
                self.assertEqual(planned['schedule']['matrix_engine'],'sve')
                exe=compiler.build(kernel,backend=backend,schedule=Schedule(**{**planned['schedule'],'output_layout':'strided'}))
                self.assertEqual(exe.workspace_bytes,0)
                for data in (raw,raw[...,::-1],np.ascontiguousarray(raw.swapaxes(-1,-2)).swapaxes(-1,-2)):
                    expected=kernel.interpret(x=data,w=weights)
                    before=data.copy()
                    for mode in ('plain','reverse','padded','transpose'):
                        allocations=[destination(want.shape,'f4',mode) for want in expected]
                        call=exe.prepare(x=data,w=weights,outputs=[item[1] for item in allocations])
                        for _ in range(2):
                            call()
                            for (storage,out,touched),want in zip(allocations,expected):
                                np.testing.assert_array_equal(out.view('uint32'),want.view('uint32'))
                                np.testing.assert_array_equal(storage[~touched],93)
                            np.testing.assert_array_equal(data.view('uint32'),before.view('uint32'))

    def test_multiple_producers_and_ordered_cancellation(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'producer-order')
        x=input_tensor('x',(5,17))
        a,b=x+0.,x*2
        total=(a+b).sum(0,order='ordered')
        kernel=Kernel('producer_order',(total,b,a))
        data=np.broadcast_to(np.array([1e20,1.,-1e20,3.,4.],dtype='f4')[:,None],(5,17)).copy()
        expected=kernel.interpret(x=data)
        for backend in ('c','llvm'):
            planned=compiler.plan(kernel,backend=backend,target=Target.host())
            exe=compiler.build(kernel,backend=backend,schedule=Schedule(**planned['schedule']))
            for got,want in zip(exe(x=data),expected):
                np.testing.assert_array_equal(got.view('uint32'),want.view('uint32'))
