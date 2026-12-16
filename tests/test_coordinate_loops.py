"""Coordinate-preserving traversal of multidimensional affine output groups."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor, select
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.ir import as_tensor


def graph(shape, kind='arithmetic', dtype='f32'):
    axis = next((i for i in range(len(shape)-1,-1,-1) if shape[i] != 1),len(shape)-1)
    physical = list(shape); physical[axis] += 2
    x = input_tensor('x', tuple(physical), dtype)
    parts=[]
    for offset in range(3):
        region=[slice(None)]*len(shape);region[axis]=slice(offset,offset+shape[axis])
        parts.append(x[tuple(region)].cast('f32'))
    a,b,c=parts
    if kind=='exp':
        shared=((a+b+c)*.125).exp()
    else:
        shared=.25*(a+b+c)+1.
        if kind=='predicated':
            sign=select(a.bitcast('i32')<0,as_tensor(-1.,'f32'),1.)
            shared=shared+sign*(a-c)*.5
    return Kernel('coordinate_'+kind,(shared+a,shared-b))


def operations(body):
    for ins in body:
        yield ins
        yield from operations(ins.body)


class CoordinateLoopTests(unittest.TestCase):
    def test_integer_only_outputs_retain_preceding_source(self):
        x=input_tensor('x',(5,11,258),'i32')
        kernel=Kernel('integer_coordinates',x[...,1:]-x[...,:-1])
        target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        schedule=Schedule(matrix_engine='sve',tile=(1,16,1),output_layout='strided')
        new=lower_sve(kernel,schedule,target)
        with patch('aks.sve_coordinate_loops.output',return_value=None):
            old=lower_sve(kernel,schedule,target)
        for emitter in (VectorCEmitter,VectorLLVMEmitter):
            self.assertEqual(emitter().emit(new),emitter().emit(old))

    def test_outer_coordinate_decoding_is_removed(self):
        for bits in (128,384,512,2048):
            target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=bits)
            schedule=Schedule(matrix_engine='sve',tile=(1,bits//32,1),output_layout='strided')
            columns=2*(bits//32)-1
            for shape in ((3,7,columns),(2,1,7,columns),(2,3,columns,1)):
                kernel=graph(shape)
                program=lower_sve(kernel,schedule,target)
                self.assertEqual(program.workspace_bytes,0)
                with patch('aks.sve_coordinate_loops.output',return_value=None):
                    previous=lower_sve(kernel,schedule,target)
                count=lambda body: sum(ins.op in {'rem','idiv'} for ins in operations(body))
                self.assertLess(count(program.body),count(previous.body))
                for emitter in (VectorCEmitter,VectorLLVMEmitter):emitter().emit(program)

    def test_existing_grouped_and_row_reuse_paths_keep_sources(self):
        target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        for shape,tile in (((3,7,129),(1,32,1)),((3,7,31),(2,16,1)),
                           ((1,7,31),(1,16,1)),((3,0,31),(1,16,1))):
            kernel=graph(shape)
            schedule=Schedule(matrix_engine='sve',tile=tile,output_layout='strided')
            new=lower_sve(kernel,schedule,target)
            with patch('aks.sve_coordinate_loops.output',return_value=None):
                old=lower_sve(kernel,schedule,target)
            for emitter in (VectorCEmitter,VectorLLVMEmitter):
                self.assertEqual(emitter().emit(new),emitter().emit(old))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm worker')
class NativeCoordinateLoopTests(unittest.TestCase):
    def test_integer_fallback_with_long_strided_outputs(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'coordinate-single')
        x=input_tensor('x',(3,7,130),'i32')
        kernel=Kernel('coordinate_integer',x[...,1:]-x[...,:-1])
        raw=np.arange(3*7*130,dtype='i4').reshape(3,7,130)
        for backend in ('c','llvm'):
            schedule=Schedule(matrix_engine='sve',tile=(1,16,1),output_layout='strided')
            exe=compiler.build(kernel,backend=backend,schedule=schedule)
            self.assertEqual(exe.workspace_bytes,0)
            for data in (raw,raw[...,::-1],np.ascontiguousarray(raw.swapaxes(0,2)).swapaxes(0,2)):
                storage,output,touched=destination((3,7,129),'i4','reverse')
                call=exe.prepare(x=data,outputs=[output])
                call()
                np.testing.assert_array_equal(output,data[...,1:]-data[...,:-1])
                np.testing.assert_array_equal(storage[~touched],93)

    def test_ranks_types_layouts_special_values_and_output_guards(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'coordinate-loops')
        cases=[((3,7,31),'f32','f4'),((2,1,7,17),'f16','f2'),
               ((2,3,17,1),'i8','i1')]
        for shape,dtype,storage in cases:
            kernel=graph(shape,dtype=dtype)
            values=np.array([0.,-0.,1.,-1.,np.inf,-np.inf,np.nan,1.e-38],dtype=storage) if dtype!='i8' else np.arange(-5,7,dtype=storage)
            raw=np.resize(values,np.prod(kernel.inputs[0].shape)).reshape(kernel.inputs[0].shape)
            for backend in ('c','llvm'):
                plan=compiler.plan(kernel,backend=backend,target=Target.host())
                schedule=replace(Schedule(**plan['schedule']),output_layout='strided')
                with patch('aks.sve_coordinate_loops.output',return_value=None):
                    old=compiler.build(kernel,backend=backend,schedule=schedule)
                new=compiler.build(kernel,backend=backend,schedule=schedule)
                self.assertEqual(new.workspace_bytes,0)
                for layout in ('plain','reverse','padded'):
                    inputs=raw if layout=='plain' else raw[::-1] if layout=='reverse' else np.ascontiguousarray(raw.swapaxes(0,1)).swapaxes(0,1)
                    before=inputs.view('u'+str(inputs.itemsize)).copy()
                    allocations=[destination(n.shape,'f4',layout) for n in kernel.outputs]
                    expected=[np.empty(n.shape,'f4') for n in kernel.outputs]
                    prior=old.prepare(x=inputs,outputs=expected)
                    call=new.prepare(x=inputs,outputs=[d[1] for d in allocations])
                    for _ in range(2):
                        prior();call()
                        for (owner,got,touched),want in zip(allocations,expected):
                            np.testing.assert_array_equal(got.view('u4'),want.view('u4'))
                            np.testing.assert_array_equal(owner[~touched],93)
                        np.testing.assert_array_equal(inputs.view('u'+str(inputs.itemsize)),before)
