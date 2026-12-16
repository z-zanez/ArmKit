"""Execution-mask simplification keeps source proofs, effects and scope."""
from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from aks import Buffer,Kernel,Schedule,arange,constant_table,input_tensor,kernel,load,store
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter,VectorLLVMEmitter
from aks.atomic_memory import _walk
from aks.grid_intervals import Bounds
from aks.ir import as_tensor
from aks.reference_ranges import executable_mask,interval,scoped
from aks.source_memory import buffer_input
from aks.testing import guarded_empty
from test_atomic_memory import NATIVE,host_function
from test_auto_schedule import TARGET
from test_source_memory import invoke_program

@kernel
def counted(buffer,count=4,factor=17):
    result=constant_table((0.,)).broadcast_to((17,))
    for i in range(count):
        position=i*factor+arange(17)
        value=load(buffer,position,mask=(position>=0)&(position<buffer.extent(0)),other=0.)
        result=result+value
    return result

@kernel
def nested(buffer,enabled,count=3):
    result=constant_table((0.,)).broadcast_to((17,))
    for i in range(count):
        if enabled:
            for j in range(2):
                position=(i*2+j)*17+arange(17)
                result=result+load(buffer,position,mask=(position>=0)&(position<buffer.extent(0)))
        else:
            step=0
            while step<2:
                position=i*34+step*17+arange(17)
                result=result+load(buffer,position,mask=(position>=0)&(position<buffer.extent(0)))
                step+=1
    return result

@kernel
def eager_failure(buffer,origin):
    store(buffer,0,7.)
    result=constant_table((0.,)).broadcast_to((17,))
    for i in range(4):
        position=origin+i*17+arange(17)
        result=result+load(buffer,position,mask=i<4)
    return result

@kernel
def checked(buffer,accepted):
    store(buffer,0,7.)
    result=constant_table((0.,)).broadcast_to((17,))
    for i in range(4):
        assert accepted, 'range check'
        position=i*17+arange(17)
        result=result+load(buffer,position,mask=(position>=0)&(position<buffer.extent(0)))
    return result

def public_counted(buffer:Buffer):
    return counted(buffer)

def previous():
    return patch('aks.sve_reference.executable_mask',side_effect=lambda mask,bindings,**options:mask)

def program(graph,bits=512):
    return lower_sve(graph,Schedule(matrix_engine='sve',tile=(1,bits//32,1)),replace(TARGET,sve_bits=bits))

class ReferenceRangeTests(unittest.TestCase):
    def test_bounds_keep_overflow_and_unknown_values(self):
        i=input_tensor('iteration',(),'i32'); lane=arange(17)
        bindings={i:Bounds(0,3)}
        self.assertEqual(interval(i*17+lane,{},bindings),Bounds(0,67))
        self.assertIsNone(interval(i*17+lane,{}))
        self.assertEqual(interval(i*1073741824+lane,{},bindings),Bounds(-2147483648,2147483647))
        for mask in ((i*17+lane<68),(i*17+lane>=0)):
            self.assertIs(executable_mask(mask,bindings).attr('value'),True)
        mask=(i*1073741824+lane<68)
        self.assertIs(executable_mask(mask,bindings),mask)
        self.assertEqual(interval((i*17+67)//17,{},bindings),Bounds(3,6))
        self.assertIsNone(interval(i//as_tensor(0,'i32'),{},bindings))
        self.assertIsNone(interval(as_tensor(-2147483648,'i32')//as_tensor(-1,'i32'),{},bindings))

    def test_executable_mask_preserves_original_and_eager_effects(self):
        from aks.assertions import after,assertion
        i=input_tensor('i',(),'i32'); x=input_tensor('x',(17,),'i32')
        mask=(i<4)&(x>=0)
        graph=Kernel('original',mask); before=graph.to_json()
        optimized=executable_mask(mask,{i:Bounds(0,3)})
        self.assertEqual(graph.to_json(),before)
        self.assertIs(optimized,mask.args[1])
        token=assertion(as_tensor(0,'i32'),False,'required','range')
        effect=after(token,i<4)
        self.assertIs(executable_mask(effect,{i:Bounds(0,3)}),effect)
        self.assertIs(executable_mask(effect,{i:Bounds(0,3)},completed=lambda value:False),effect)
        constant=executable_mask(effect,{i:Bounds(0,3)},completed=lambda value:value is token)
        self.assertIs(constant.attr('value'),True)

    def test_loop_codegen_and_scope_restoration(self):
        from llvmlite import binding
        graph=counted.trace(buffer_input('buffer',(68,),'f32'))
        for bits in (128,256,512):
            with previous(): old=program(graph,bits)
            new=program(graph,bits)
            self.assertEqual(old.workspace_bytes,new.workspace_bytes)
            self.assertEqual(old.kernel.to_json(),new.kernel.to_json())
            old_work=sum(i.op.startswith('arm_integer_') for i in _walk(old.body))
            new_work=sum(i.op.startswith('arm_integer_') for i in _walk(new.body))
            self.assertLess(new_work,old_work)
            for emitter in (VectorCEmitter,VectorLLVMEmitter):
                self.assertNotEqual(emitter().emit(old),emitter().emit(new))
            binding.parse_assembly(VectorLLVMEmitter().emit(new)).verify()
        loop=next(n for n in graph.nodes if n.op=='loop_result')
        from aks.control_flow import loop_region
        body=loop_region(loop)
        sentinel=input_tensor('outer',(),'i32')
        old={sentinel:Bounds(1,2)}
        driver=SimpleNamespace(reference_ranges=old,loop_body=lambda n:body)
        @scoped
        def fail(driver,node):
            iteration=next(n for n in body.inputs if n.attr('name')=='iteration')
            self.assertEqual(driver.reference_ranges[iteration],Bounds(0,3))
            self.assertFalse(any(n.attr('name').startswith('state_') for n in driver.reference_ranges))
            raise RuntimeError('scope test')
        with self.assertRaisesRegex(RuntimeError,'scope test'): fail(driver,loop)
        self.assertIs(driver.reference_ranges,old)

    def test_mixed_sme_retains_original_lowering(self):
        from aks.arm import lower_sme
        from aks.arm_codegen import ArmCEmitter,ArmLLVMEmitter
        from test_region_sme import tiled_product
        graph=kernel(tiled_product).trace(buffer_input('a',(13,19)),
            buffer_input('b',(19,29)),buffer_input('destination',(13,29)),
            input_tensor('initial',(16,32)),3)
        schedule=Schedule(matrix_engine='sme',workspace_reuse=True)
        with previous(): old=lower_sme(graph,schedule,TARGET)
        new=lower_sme(graph,schedule,TARGET)
        self.assertEqual(old.workspace_bytes,new.workspace_bytes)
        for emitter in (ArmCEmitter,ArmLLVMEmitter):
            self.assertEqual(emitter().emit(old),emitter().emit(new))
        from aks.control_flow import loop_region
        counted_graph=counted.trace(buffer_input('buffer',(68,),'f32'))
        loop=next(n for n in counted_graph.nodes if n.op=='loop_result')
        body=loop_region(loop)
        outer={}
        driver=SimpleNamespace(matrix_schedule=schedule,private_read_ranges=outer,
                               loop_body=lambda n:body)
        @scoped
        def check_scope(driver,node):
            self.assertFalse(hasattr(driver,'reference_ranges'))
            iteration=next(n for n in body.inputs if n.attr('name')=='iteration')
            position=iteration*17+arange(17)
            span=interval(position,{},driver.private_read_ranges,effect_values=True)
            self.assertEqual(span,Bounds(0,67))
            self.assertFalse(any(n.attr('name').startswith('state_')
                                 for n in driver.private_read_ranges))
        check_scope(driver,loop)
        self.assertIs(driver.private_read_ranges,outer)

    def test_root_dynamic_count_and_wrapping_keep_original_sources(self):
        graph=counted.trace(buffer_input('buffer',(68,),'f32'),input_tensor('count',(),'i32'))
        with previous(): old=program(graph)
        self.assertEqual(VectorCEmitter().emit(old),VectorCEmitter().emit(program(graph)))
        graph=counted.trace(buffer_input('buffer',(68,),'f32'),4,1073741824)
        with previous(): old=program(graph)
        self.assertEqual(VectorCEmitter().emit(old),VectorCEmitter().emit(program(graph)))

@unittest.skipUnless(NATIVE,'scheduled LX2 execution required')
class NativeReferenceRangeTests(unittest.TestCase):
    def test_mixed_sme_private_read_tails(self):
        from aks import for_loop, gather
        from aks.runtime import Compiler
        rows, width = 3, 17
        source = np.arange(rows * width, dtype='f4').reshape(rows, width)
        identity = np.eye(width, dtype='f4')
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'mixed-reads')
        schedule = Schedule(matrix_engine='sme', workspace_reuse=True)
        for offset in (0, 18, -1):
            def step(iteration, state, matrix):
                lane = arange(width)
                value = gather(state.reshape(rows * width), iteration * width + lane + offset,
                               mask=(lane % 3).ne(1), other=-2.)
                return state @ matrix + value
            graph = Kernel('mixed_private_reads', for_loop(rows, input_tensor('x', (rows, width)),
                           step, captures=(input_tensor('matrix', (width, width)),)))
            expected = source.copy()
            for row in range(rows):
                index = row * width + np.arange(width) + offset
                valid = (index >= 0) & (index < expected.size) & (np.arange(width) % 3 != 1)
                values = np.full(width, -2., dtype='f4')
                values[valid] = expected.ravel()[index[valid]]
                expected = expected + values
            for backend in ('c', 'llvm'):
                with self.subTest(offset=offset, backend=backend):
                    exe = compiler.build(graph, schedule=schedule, backend=backend)
                    out = guarded_empty(expected.shape, 'f4')
                    work = guarded_empty((exe.workspace_bytes,), 'u1')
                    got, = exe.prepare(x=source, matrix=identity, outputs=(out.array,),
                                       workspace=work.array)()
                    np.testing.assert_array_equal(got, expected)
                    out.check()
                    work.check()

    def compare(self,graph,cases):
        with previous(): old=program(graph)
        new=program(graph)
        for backend in ('c','llvm'):
            with ExitStack() as stack:
                functions=[stack.enter_context(host_function(p,backend)) for p in (old,new)]
                guards=[guarded_empty((p.workspace_bytes,),'u1') for p in (old,new)]
                for fn,guard in zip(functions,guards): fn.workspace_owner=guard.array
                for data in cases:
                    actual=[]
                    for fn in functions:
                        copied={k:v.copy() for k,v in data.items()}
                        status,outputs=invoke_program(fn,graph,copied)
                        actual.append((status,outputs,copied['buffer']))
                    self.assertEqual(actual[0][0],actual[1][0])
                    for a,b in zip(actual[0][1],actual[1][1]):
                        np.testing.assert_array_equal(a.view('u1'),b.view('u1'))
                    np.testing.assert_array_equal(actual[0][2].view('u1'),actual[1][2].view('u1'))
                    for guard in guards: guard.check()

    def test_nested_captures_while_state_and_tails(self):
        for length in (68,97,102):
            graph=nested.trace(buffer_input('buffer',(length,),'f32'),input_tensor('enabled',(),'bool'))
            self.compare(graph,[dict(buffer=np.arange(length,dtype='f4'),enabled=np.array(flag))
                                for flag in (False,True)])
        for count in (-1,0,1,4,5):
            graph=counted.trace(buffer_input('buffer',(68,),'f32'),count)
            self.compare(graph,[dict(buffer=np.arange(68,dtype='f4'))])

    def test_bounds_failure_preserves_preceding_write(self):
        graph=eager_failure.trace(buffer_input('buffer',(68,),'f32'),input_tensor('origin',(),'i32'))
        self.compare(graph,[dict(buffer=np.arange(68,dtype='f4'),origin=np.array(origin,'i4'))
                            for origin in (-2147483648,-1,0,1,2147483647)])
        graph=checked.trace(buffer_input('buffer',(68,),'f32'),input_tensor('accepted',(),'bool'))
        self.compare(graph,[dict(buffer=np.arange(68,dtype='f4'),accepted=np.array(flag))
                            for flag in (False,True)])

    def test_normal_entry_replay_and_compiler_free_export(self):
        from aks import jit,load_function
        from aks.runtime import Compiler
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'range-bundles'
        compiler=Compiler(cache_dir=root/'cache')
        buffer=np.arange(68,dtype='f4')
        for backend in ('c','llvm'):
            with jit(public_counted,compiler=compiler,backend=backend) as fn:
                with fn.prepare(buffer) as call:
                    for _ in range(2):
                        result=call(); result=result[0] if isinstance(result,tuple) else result
                        np.testing.assert_array_equal(result,buffer.reshape(4,17).sum(0))
                        buffer[:]*=-.5
                    bundle=call.export(root/backend)
            with patch.object(Compiler,'build',side_effect=AssertionError('unexpected recompilation')):
                with load_function(bundle) as fn:
                    result=fn(buffer); result=result[0] if isinstance(result,tuple) else result
                    np.testing.assert_array_equal(result,buffer.reshape(4,17).sum(0))
