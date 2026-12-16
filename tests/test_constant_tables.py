"""Embedded immutable table semantics, bounds, serialization and both emitters."""
import os
import unittest
import numpy as np

from aks import Kernel, Schedule, Target, constant_table, input_tensor, kernel
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from test_atomic_memory import CC, HAVE_LLVM, host_function
from test_source_memory import invoke_program


@kernel
def lookup(indices):
    return constant_table((1.,-0.,3.,4.)).gather(indices,other=-9)


@kernel
def conditional_lookup(indices,flag):
    if flag:
        return constant_table((1.,2.,3.)).gather(indices)
    else:
        return constant_table((4.,5.,6.)).gather(indices)


class TableTests(unittest.TestCase):
    def test_types_roundtrip_and_immutable_values(self):
        for dtype,values in (('f16',[1.,-0.,.25]),('bf16',[1.,-0.,.25]),('f32',[1.,-0.,.25]),
                             ('f64',[1.,-0.,.25]),('i8',[-128,0,127]),('u8',[0,128,255]),
                             ('i32',[-2147483648,0,2147483647]),('bool',[False,True,False])):
            table = constant_table(values,dtype)
            graph = Kernel('table',table)
            values[0] = 0
            for compact in (True,False):
                restored = Kernel.from_json(graph.to_json(compact=compact))
                self.assertEqual(restored.digest,graph.digest)
                expected = np.asarray(table.attr('values'),dtype=table.dtype.numpy_name)
                actual = restored.interpret()[0]
                np.testing.assert_array_equal(actual,expected)
                if table.dtype.floating:
                    np.testing.assert_array_equal(np.signbit(actual),np.signbit(expected))
        with self.assertRaises(TypeError): constant_table(np.arange(3))
        for values,dtype in (([float('nan')],'f32'),([float('inf')],'f64'),([128],'i8'),([1],'bool'),([1e40],'f32')):
            with self.assertRaises((TypeError,ValueError)): constant_table(values,dtype)
        with self.assertRaises(TypeError): constant_table([input_tensor('x',())])

    def test_empty_masked_and_source(self):
        indices = np.array([-1,0,1,3,4,2147483647],'i4')
        graph = lookup.trace(input_tensor('indices',indices.shape,'i32'))
        np.testing.assert_array_equal(graph.interpret(indices=indices)[0],[-9,1,-0.,4,-9,-9])
        empty = Kernel('empty',constant_table((),dtype='f32').gather(input_tensor('indices',indices.shape,'i32'),other=7))
        np.testing.assert_array_equal(empty.interpret(indices=indices)[0],np.full(indices.shape,7,'f4'))
        self.assertEqual(Kernel('empty_table',constant_table(())).interpret()[0].shape,(0,))

    def test_emitters_deduplicate_and_preserve_signed_zero(self):
        a,b,c = constant_table((1.,-0.)),constant_table((1.,-0.)),constant_table((1.,0.))
        graph = Kernel('tables',(a+b,c))
        source = CEmitter().emit(lower(graph))
        self.assertEqual(source.count('static const float aks_table_'),2)
        source = LLVMEmitter().emit(lower(graph))
        self.assertEqual(source.count(' = private constant '),2)
        from llvmlite import binding
        binding.parse_assembly(source).verify()

    def test_sve_codegen_all_storage_types(self):
        from test_auto_schedule import offline_compiler,TARGET
        from llvmlite import binding
        compiler = offline_compiler()
        for dtype in ('f16','bf16','f32','i8','u8','i32','bool'):
            values = (False,True,False) if dtype == 'bool' else (0,1,2)
            table = constant_table(values,dtype)
            graph = Kernel('lookup',table.gather(input_tensor('i',(7,),'i32')))
            for backend in ('c','llvm'):
                source,_,_ = compiler._source(graph,backend,Schedule(matrix_engine='sve',tile=(1,16,1)),TARGET)
                self.assertIn('aks_table_',source)
                if backend == 'llvm': binding.parse_assembly(source).verify()


class ExecutionChecks:
    def test_tables_inside_lazy_regions(self):
        graph = conditional_lookup.trace(input_tensor('indices',(3,),'i32'),input_tensor('flag',(),'bool'))
        program = lower(graph)
        with host_function(program,self.backend) as function:
            function.workspace_owner = np.empty((program.workspace_bytes+7)//8,'f8')
            for flag in (True,False,True):
                arrays = dict(indices=np.array([2,-1,0],'i4'),flag=np.array(flag))
                status,actual = invoke_program(function,graph,arrays)
                self.assertEqual(status,0)
                np.testing.assert_array_equal(actual[0],[3,0,1] if flag else [6,0,4])

    def test_embedded_tables_and_guarded_lookup(self):
        for dtype in ('f32','f64','bf16','i8','u8','i32','bool'):
            values = (False,True,False) if dtype == 'bool' else (-0.,1.25,-2.5) if dtype in ('f32','f64','bf16') else (0,1,2)
            table = constant_table(values,dtype)
            indices = np.array([-1,0,1,2,3,2147483647],'i4')
            graph = Kernel('tables',(table,table.gather(input_tensor('indices',indices.shape,'i32'))))
            with host_function(lower(graph),self.backend) as function:
                function.workspace_owner = np.empty(0,'f8')
                status,actual = invoke_program(function,graph,dict(indices=indices))
                self.assertEqual(status,0)
                expected = graph.interpret(indices=indices)
                for a,b in zip(actual,expected):
                    np.testing.assert_array_equal(a,b)
                    if dtype in ('f32','f64','bf16'): np.testing.assert_array_equal(np.signbit(a),np.signbit(b))
        graph = Kernel('zero',constant_table((),dtype='f32').gather(input_tensor('i',(1,),'i32'),other=7))
        with host_function(lower(graph),self.backend) as function:
            function.workspace_owner = np.empty(0,'f8')
            status,actual = invoke_program(function,graph,dict(i=np.array([0],'i4')))
            self.assertEqual(status,0)
            np.testing.assert_array_equal(actual[0],[7])


@unittest.skipUnless(CC,'host C compiler required')
class TableCTests(ExecutionChecks,unittest.TestCase): backend='c'


@unittest.skipUnless(HAVE_LLVM,'host LLVM runtime required')
class TableLLVMTests(ExecutionChecks,unittest.TestCase): backend='llvm'


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm execution required')
class NativeTableTests(unittest.TestCase):
    def test_sve_table_guards(self):
        from aks.runtime import Compiler
        compiler,target = Compiler(),Target.host()
        indices = np.array([-1,0,1,2,3,2147483647],'i4')
        for dtype in ('f16','bf16','f32','i8','u8','i32','bool'):
            values = (False,True,False) if dtype == 'bool' else (0,1,2)
            graph = Kernel('lookup',constant_table(values,dtype).gather(input_tensor('i',indices.shape,'i32')))
            for backend in ('c','llvm'):
                exe = compiler.build(graph,backend=backend,schedule=Schedule(matrix_engine='sve',tile=(1,target.sve_bits//32,1)))
                np.testing.assert_array_equal(exe(i=indices)[0],graph.interpret(i=indices)[0])


if __name__ == '__main__': unittest.main()
