"""Typed immutable tables use the same masked loads as external SVE inputs."""
import os
from pathlib import Path
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, constant_table, input_tensor, jit
from aks.arm import lower_sve
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from aks.vector_phases import walk
from test_auto_schedule import TARGET, offline_compiler


CASES = {
    'f32': (-0., 1.25, -2.5, 2**-126, 2**-149),
    'f16': (-0., 1.00048828125, 1.00146484375, 2**-24, 65504., -2**-24),
    'bf16': (-0., 1.00390625, 1.01171875, 2**-133, -2.5),
    'i32': (-2147483648, 2147483647, 0, 31, -1),
    'i8': (-128, 127, 0, -1, 3),
    'u8': (0, 255, 128, 1, 3),
    'bool': (False, True, True, False, True),
}


def table_for(dtype, length):
    values = CASES[dtype]
    return constant_table(tuple(values[i % len(values)] for i in range(length)), dtype)


def assert_bits(test, actual, expected):
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertEqual(actual.shape, expected.shape)
    np.testing.assert_array_equal(actual.view('u' + str(actual.itemsize)),
                                  expected.view('u' + str(expected.itemsize)))


class VectorTableTests(unittest.TestCase):
    def test_direct_table_outputs_use_the_table_lowerer(self):
        from llvmlite import binding
        compiler = offline_compiler()
        schedule = Schedule(matrix_engine='sve',tile=(1,16,1))
        for dtype in CASES:
            for length in (0,3):
                graph = Kernel('direct_table',table_for(dtype,length))
                for backend in ('c','llvm'):
                    source,_,_ = compiler._source(graph,backend,schedule,TARGET)
                    if backend == 'llvm':
                        binding.parse_assembly(source).verify()

    def test_contiguous_tables_and_lookups_avoid_lane_assembly(self):
        schedule = Schedule(matrix_engine='sve', tile=(1,16,1))
        compiler = offline_compiler()
        from llvmlite import binding
        for dtype in CASES:
            table = table_for(dtype, 33)
            views = table.broadcast_to((5,33))
            index = input_tensor('index', (5,33), 'i32')
            mask = input_tensor('mask', (5,33), 'bool')
            for output in (views, views.transpose(1,0), table.gather(index, mask=mask)):
                graph = Kernel('typed_table', output)
                program = lower_sve(graph, schedule, TARGET)
                ops = tuple(walk(program.body))
                self.assertNotIn('arm_lane_predicate', [i.op for i in ops])
                self.assertTrue(any(i.op == 'table_load' or
                                    i.op == 'arm_gather' and 'table' in i.attrs for i in ops))
                for backend in ('c','llvm'):
                    source,_,_ = compiler._source(graph, backend, schedule, TARGET)
                    if backend == 'llvm':
                        binding.parse_assembly(source).verify()

    def test_half_scalar_and_vector_share_compact_storage(self):
        table = table_for('f16', 17)
        graph = Kernel('half_table', (table, table[::-1]))
        source = CEmitter().emit(lower(graph))
        self.assertIn('static const uint16_t aks_table_', source)
        self.assertNotIn('static const _Float16 aks_table_', source)
        self.assertIn('__builtin_memcpy', source)
        from llvmlite import binding
        binding.parse_assembly(LLVMEmitter().emit(lower(graph))).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeVectorTableTests(unittest.TestCase):
    def setUp(self):
        from aks.runtime import Compiler
        self.compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'vector-tables')
        self.schedule = Schedule(matrix_engine='sve', tile=(1,Target.host().sve_bits//32,1))

    def check_graph(self, graph, arrays):
        from aks.testing import guarded_empty
        for backend in ('c','llvm'):
            exe = self.compiler.build(graph, backend=backend, schedule=self.schedule)
            outputs = [guarded_empty(n.shape,n.dtype.numpy_name) for n in graph.outputs]
            ws = guarded_empty((exe.workspace_bytes,), 'u1')
            call = exe.prepare(**arrays, outputs=tuple(o.array for o in outputs), workspace=ws.array)
            for _ in range(2):
                call()
                for got, expected in zip(outputs, graph.interpret(**arrays)):
                    assert_bits(self, got.array, expected)
                for guard in (*outputs,ws):
                    guard.check()

    def test_views_tails_and_half_rounding(self):
        for dtype in CASES:
            for length in (3,17,33):
                table = table_for(dtype, length)
                view = table.broadcast_to((5,length))
                self.check_graph(Kernel('table_views', (view, view.transpose(1,0), table[::-1])), {})

    def test_direct_table_outputs_including_empty(self):
        for dtype in CASES:
            for length in (0,3,17):
                self.check_graph(Kernel('direct_table',table_for(dtype,length)), {})

    def test_masked_lookup_extreme_indices_and_replay(self):
        for dtype in CASES:
            table = table_for(dtype, 17)
            indices = np.resize(np.array([-2147483648,-1,0,1,5,16,17,2147483647], 'i4'),(3,33))
            mask = np.arange(99).reshape(3,33) % 3 != 0
            node = input_tensor('index',indices.shape,'i32')
            active = input_tensor('mask',mask.shape,'bool')
            result = table.gather(node, mask=active, other=True if dtype == 'bool' else 1)
            self.check_graph(Kernel('table_lookup',result),dict(index=indices, mask=mask))

    def test_scalar_half_codegen_preserves_bits(self):
        from test_atomic_memory import host_function
        from test_source_memory import invoke_program
        table = table_for('f16', 17)
        graph = Kernel('scalar_half_tables',(table,table[::-1]))
        for backend in ('c','llvm'):
            program = lower(graph)
            with host_function(program,backend) as function:
                function.workspace_owner = np.empty((program.workspace_bytes+7)//8,'f8')
                status, actual = invoke_program(function,graph,{})
                self.assertEqual(status,0)
                for got, expected in zip(actual,graph.interpret()):
                    assert_bits(self,got,expected)

    def test_normal_dsl_entry_refreshes_runtime_inputs(self):
        def lookup(index):
            return constant_table((1.25,-0.,-2.5,8.)).gather(index,other=-9)
        for backend in ('c','llvm'):
            indices = np.arange(33,dtype='i4') % 7 - 2
            with jit(lookup,compiler=self.compiler,backend=backend) as function:
                exe = function.compile(indices)
                with exe.prepare(indices) as call:
                    for shift in (0,1,-3):
                        indices[:] += shift
                        call()
                        graph = Kernel('lookup',lookup(input_tensor('index',indices.shape,'i32')))
                        assert_bits(self,call.outputs,graph.interpret(index=indices)[0])


if __name__ == '__main__':
    unittest.main()
