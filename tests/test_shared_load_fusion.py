"""Shared read profitability without counting descriptors or changing arithmetic."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from aks.output_fusion import output_groups
from aks.transforms import common_subexpressions


def graph(shape, count=4, views=False, dtype='f32'):
    if views:
        source = input_tensor('x', (count, *shape[:-1], shape[-1]+1), dtype)
        items = [source[(i, *(slice(None) for _ in shape[:-1]), slice(1, None))] for i in range(count)]
    else:
        items = [input_tensor('x'+str(i), shape, dtype) for i in range(count)]
    left, right = items[0], items[0]*2
    for i, item in enumerate(items[1:], 1):
        left, right = left+item, right+item*(i+2)
    return common_subexpressions(Kernel('shared_loads', (left, right)))


class SharedLoadFusionTests(unittest.TestCase):
    def test_private_snapshots_are_real_reads(self):
        for count in (2,4,6,17):
            kernel = graph((3,33),count)
            materialized = {node:(i*4096,'f32') for i,node in enumerate(kernel.inputs)}
            self.assertEqual(output_groups(kernel.outputs,materialized),output_groups(kernel.outputs,{}))

    def test_reads_and_views_are_counted_once(self):
        for views in (False, True):
            for count in (4, 6, 9):
                kernel = graph((3, 33), count, views)
                self.assertEqual([len(g) for g in output_groups(kernel.outputs, {})], [2])
            for count in (2, 17):
                kernel = graph((3, 33), count, views)
                self.assertEqual([len(g) for g in output_groups(kernel.outputs, {})], [1, 1])

    def test_scalars_broadcasts_and_mismatched_strategies_decline(self):
        kernel = graph((), 4)
        self.assertEqual([len(g) for g in output_groups(kernel.outputs, {})], [1, 1])
        kernel = graph((3, 33), 4)
        self.assertEqual([len(g) for g in output_groups(kernel.outputs, {}, ('a', 'b'))], [1, 1])
        base = graph((1, 33), 4)
        x = input_tensor('extra', (3, 33))
        kernel = common_subexpressions(Kernel('broadcasts', tuple(output+x for output in base.outputs)))
        self.assertEqual([len(g) for g in output_groups(kernel.outputs, {})], [1, 1])

    def test_view_descriptors_are_not_extra_loads(self):
        x = input_tensor('x', (3, 33))
        first, second = x[:, ::-1], x[::-1, :]
        kernel = common_subexpressions(Kernel('views', (first+second, first*2+second*3)))
        self.assertEqual([len(g) for g in output_groups(kernel.outputs, {})], [1, 1])

    def test_gather_bases_are_not_linear_vector_reads(self):
        indices = input_tensor('indices', (33,), 'i32')
        sources = [input_tensor('x'+str(i), (33,)) for i in range(4)]
        values = [source.gather(indices) for source in sources]
        left, right = values[0], values[0]*2
        for i, value in enumerate(values[1:], 1):
            left, right = left+value, right+value*(i+2)
        kernel = common_subexpressions(Kernel('gather_bases', (left, right)))
        self.assertEqual([len(g) for g in output_groups(kernel.outputs, {})], [1, 1])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1', 'allocated Arm worker')
class NativeSharedLoadFusionTests(unittest.TestCase):
    def test_private_reduction_outputs_and_strides(self):
        from unittest.mock import patch
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'private-loads')
        for dtype,storage in (('f32','f4'),('i32','i4')):
            xs = [input_tensor('x'+str(i),(7,33),dtype) for i in range(4)]
            values = [x.sum(0,order='ordered') for x in xs]
            left,right = values[0],values[0]*2
            for i,value in enumerate(values[1:],1):
                left,right = left+value,right+value*(i+2)
            kernel = Kernel('private_loads',(left,right))
            arrays = {x.attr('name'):np.arange(231,dtype=storage).reshape(7,33)[:,::-1]+i
                      for i,x in enumerate(xs)}
            for backend in ('c','llvm'):
                schedule = Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
                current = compiler.build(kernel,backend=backend,schedule=schedule)
                with patch('aks.output_fusion.output_groups',side_effect=lambda outputs,*a,**kw:
                           tuple(((i,n),) for i,n in enumerate(outputs))):
                    previous = compiler.build(kernel,backend=backend,schedule=schedule)
                self.assertNotEqual(current.metadata['library_sha256'],previous.metadata['library_sha256'])
                outputs = [guarded_empty((33,),storage) for _ in range(2)]
                scratch = guarded_empty((current.workspace_bytes,),'u1')
                call = current.prepare(**arrays,outputs=tuple(x.array for x in outputs),workspace=scratch.array)
                wanted = previous(**arrays)
                original = {k:v.copy() for k,v in arrays.items()}
                for _ in range(2):
                    for a,b in zip(call(),wanted):np.testing.assert_array_equal(a.view('u4'),b.view('u4'))
                    for g in (*outputs,scratch):g.check()
                    for k,v in arrays.items():np.testing.assert_array_equal(v,original[k])

    def test_fp64_shared_input_vectors(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'shared-loads-fp64')
        for shape in ((7,), (3,129)):
            kernel=graph(shape,4,False,'f64')
            self.assertEqual([len(g) for g in output_groups(kernel.outputs,{})],[2])
            arrays={'x'+str(i):np.arange(np.prod(shape),dtype='f8').reshape(shape)/16+i for i in range(4)}
            expected=kernel.interpret(**arrays)
            for backend in ('c','llvm'):
                plan=compiler.plan(kernel,backend=backend,target=Target.host())
                self.assertEqual(plan['schedule']['matrix_engine'],'sve')
                exe=compiler.build(kernel,backend=backend,schedule=Schedule(**{**plan['schedule'],'output_layout':'strided'}))
                for mode in ('plain','transpose','reverse','padded'):
                    stores=[destination(shape,'f8',mode) for _ in expected]
                    call=exe.prepare(**arrays,outputs=[item[1] for item in stores])
                    for _ in range(2):
                        call()
                        for (storage,out,touched),want in zip(stores,expected):
                            np.testing.assert_array_equal(out.view('uint64'),want.view('uint64'))
                            np.testing.assert_array_equal(storage[~touched],93)

    def test_types_strides_and_guarded_outputs(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'shared-loads')
        for dtype, numpy_dtype in (('f32', 'f4'), ('i32', 'i4')):
            for shape in ((0, 33), (7,), (3, 129)):
                kernel=graph(shape, 4, True, dtype)
                source_shape=(4, *shape[:-1], shape[-1]+1)
                raw=np.arange(np.prod(source_shape), dtype=numpy_dtype).reshape(source_shape)
                for backend in ('c', 'llvm'):
                    plan=compiler.plan(kernel, backend=backend, target=Target.host())
                    schedule=Schedule(**{**plan['schedule'], 'output_layout':'strided'})
                    exe=compiler.build(kernel, backend=backend, schedule=schedule)
                    for data in (raw, raw[..., ::-1]):
                        before=data.copy()
                        wanted=kernel.interpret(x=data)
                        for mode in ('plain', 'transpose', 'reverse', 'padded'):
                            stores=[destination(shape, numpy_dtype, mode) for _ in wanted]
                            call=exe.prepare(x=data, outputs=[item[1] for item in stores])
                            for _ in range(2):
                                call()
                                for (storage, out, touched), expected in zip(stores, wanted):
                                    np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
                                    np.testing.assert_array_equal(storage[~touched], 93)
                                np.testing.assert_array_equal(data.view('u4'), before.view('u4'))
