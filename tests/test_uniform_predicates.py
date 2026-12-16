"""Uniform integer predicates retain inactive lanes, wraparound and scope."""
from dataclasses import replace
import os
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.lowering import Instruction, LoopProgram, Value
from aks.uniform_predicates import lower


def fixture(operation='add', lanes=16, varying=False, mixed=False):
    values = input_tensor('values', (3,), 'i32')
    item = values.sum().broadcast_to((lanes,))
    kernel = Kernel('uniform_predicates', (item,)*6)
    body = []

    def emit(name, op, dtype, *args, **attrs):
        result = Value(name, dtype)
        body.append(Instruction(op, result, args, attrs))
        return result

    zero = emit('zero', 'constant', 'i64', value=0)
    one = emit('one', 'constant', 'i64', value=1)
    two = emit('two', 'constant', 'i64', value=2)
    a = emit('a', 'load', 'i32', zero, input=0)
    b = emit('b', 'load', 'i32', one, input=0)
    count = emit('count', 'load', 'i32', two, input=0)
    count64 = emit('count64', 'cast', 'i64', count)
    pg = emit('pg', 'arm_predicate', 'vpred', count64)
    full = emit('full', 'arm_full_predicate', 'vpred')
    step = emit('step', 'constant', 'i32', value=1 if varying else 0)
    x = emit('x', 'arm_splat_i32', 'vi32', a)
    y = emit('y', 'arm_index_i32', 'vi32', b, step)
    combined = emit('combined', 'arm_integer_'+operation, 'vi32', full if mixed else pg, x, y)
    limit = emit('limit', 'constant', 'i32', value=7)
    bound = emit('bound', 'arm_splat_i32', 'vi32', limit)
    yes_scalar = emit('yes_scalar', 'constant', 'i32', value=11)
    no_scalar = emit('no_scalar', 'constant', 'i32', value=-13)
    yes = emit('yes', 'arm_splat_i32', 'vi32', yes_scalar)
    no = emit('no', 'arm_splat_i32', 'vi32', no_scalar)
    for slot, comparison in enumerate(('lt','le','gt','ge','eq','ne')):
        condition = emit('condition'+str(slot), 'arm_integer_'+comparison, 'vpred', pg, combined, bound)
        result = emit('result'+str(slot), 'arm_integer_select', 'vi32', full, condition, yes, no)
        body.append(Instruction('arm_store_i32', args=(full, zero, result), attrs={'output':slot}))
    return LoopProgram(kernel, Schedule(matrix_engine='sve', tile=(1,lanes,1)), body, 1, sve_bits=lanes*32)


class UniformPredicateTests(unittest.TestCase):
    def test_scalar_comparisons_keep_governing_predicate_and_are_idempotent(self):
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        from llvmlite import binding
        for lanes in (4,8,16,64):
            original = fixture(lanes=lanes)
            changed = lower(original)
            self.assertEqual(sum(i.op=='arm_integer_lt' for i in original.body), 1)
            self.assertFalse(any(i.op.startswith('arm_integer_') and i.result.dtype=='vpred' for i in changed.body))
            selects = [i for i in changed.body if i.op=='select' and i.result.dtype=='vpred']
            self.assertEqual(len(selects), 6)
            self.assertTrue(all(i.args[1]==Value('pg','vpred') for i in selects))
            self.assertIs(lower(changed), changed)
            binding.parse_assembly(VectorLLVMEmitter().emit(changed)).verify()
            VectorCEmitter().emit(changed)

    def test_varying_lanes_or_different_masks_are_not_scalarized(self):
        for original in (fixture(varying=True), fixture(mixed=True)):
            self.assertIs(lower(original), original)

    def test_shared_preparation_ranges_follow_inserted_instructions(self):
        from aks.preparation import PreparationRegion, validate_preparations
        original = fixture()
        setup = [ins for ins in original.body if ins.op != 'arm_store_i32']
        region = PreparationRegion(original.kernel.inputs[0], 0, 0, 0, len(setup), ())
        original = replace(original, setup=setup, body=[], preparations=(region,),
                           allocations=((0, 0, True),))
        validate_preparations(original)
        changed = lower(original)
        self.assertGreater(len(changed.setup), len(original.setup))
        self.assertEqual(changed.preparations[0].start, 0)
        self.assertEqual(changed.preparations[0].stop, len(changed.setup))
        validate_preparations(changed)

    def test_outlined_helpers_do_not_capture_outer_scalar_facts(self):
        original = fixture()
        split = next(i for i,ins in enumerate(original.body) if ins.op=='arm_integer_lt')
        for operation in ('arm_stream','arm_tile','vector_phase'):
            program = replace(original, body=original.body[:split]+[
                Instruction(operation, body=original.body[split:])])
            self.assertIs(lower(program), program)

    def test_branch_results_do_not_leak_uniform_facts(self):
        original = fixture()
        split = next(i for i,ins in enumerate(original.body) if ins.op=='arm_integer_lt')
        condition = Value('choice','bool')
        program = replace(original, body=[Instruction('if', args=(condition,), body=original.body[:split])]
                          + original.body[split:])
        self.assertIs(lower(program), program)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1', 'scheduled LX2 required')
class NativeUniformPredicateTests(unittest.TestCase):
    def test_masked_matrix_recurrence_matches_baseline(self):
        from pathlib import Path
        from unittest.mock import patch
        from aks import arange, for_loop, select
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        from aks import uniform_predicates
        a, b = input_tensor('a',(33,17)), input_tensor('b',(17,35))
        x = input_tensor('x',(33,35))
        offset, count = input_tensor('offset',(),'i32'), input_tensor('count',(),'i32')

        def body(i, state, a, b, offset):
            ids = arange(33).reshape(33,1)*3 + offset + i
            product = a @ b
            return select(ids<7, state*.25+product, state*.5-product)

        graph = Kernel('uniform_matrix_recurrence', for_loop(count,x,body,captures=(a,b,offset)))
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'uniform-recurrence')
        schedule = Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True)
        rng = np.random.default_rng(30103071)
        arrays = {name:guarded_copy(rng.uniform(-.25,.25,shape).astype('f4'))
                  for name,shape in (('a',a.shape),('b',b.shape),('x',x.shape))}
        arrays.update(offset=guarded_copy(np.array(0,'i4')),count=guarded_copy(np.array(0,'i4')))
        for backend in ('llvm','c'):
            with patch.object(uniform_predicates,'lower',side_effect=lambda p:p):
                baseline = compiler.build(graph,backend=backend,schedule=schedule)
            candidate = compiler.build(graph,backend=backend,schedule=schedule)
            outputs = [guarded_empty(x.shape,'f4') for _ in range(2)]
            scratch = [guarded_empty((exe.workspace_bytes,),'u1') for exe in (baseline,candidate)]
            calls = [exe.prepare(**{k:v.array for k,v in arrays.items()},outputs=(out.array,),workspace=ws.array)
                     for exe,out,ws in zip((baseline,candidate),outputs,scratch)]
            for trips in (-1,0,1,3):
                arrays['count'].array[...] = trips
                for start in (-100,0,5,2147483640,-2147483648):
                    arrays['offset'].array[...] = start
                    arrays['x'].array[...] = rng.uniform(-.25,.25,x.shape)
                    for call in calls: call()
                    np.testing.assert_array_equal(outputs[0].array.view('u4'),outputs[1].array.view('u4'))
                    expected = graph.interpret(**{k:v.array for k,v in arrays.items()})[0]
                    np.testing.assert_allclose(outputs[1].array,expected,rtol=3e-5,atol=3e-6)
                    for guard in (*arrays.values(),*outputs,*scratch): guard.check()

    def test_wraparound_empty_partial_full_masks_and_fresh_inputs(self):
        from test_atomic_memory import host_function
        from test_source_memory import invoke_program
        predicates = (lambda x:x<7, lambda x:x<=7, lambda x:x>7,
                      lambda x:x>=7, lambda x:x==7, lambda x:x!=7)
        for backend in ('llvm','c'):
            for operation in ('add','sub','mul'):
                program = lower(fixture(operation))
                with host_function(program, backend) as fn:
                    fn.workspace_owner = np.empty(1, 'u1')
                    for a,b in ((1,6),(8,-1),(0,7),(2147483647,1),(-2147483648,-1),
                                (-2147483648,-2147483648),(1234567,-7654321)):
                        raw = {'add':a+b, 'sub':a-b, 'mul':a*b}[operation]
                        wrapped = (raw + 2**31) % 2**32 - 2**31
                        for count in (0,1,7,15,16,17):
                            status, outputs = invoke_program(fn, program.kernel,
                                {'values':np.array([a,b,count], 'i4')})
                            self.assertEqual(status,0)
                            for actual,test in zip(outputs,predicates):
                                expected = np.where((np.arange(16)<count)&test(wrapped),11,-13).astype('i4')
                                np.testing.assert_array_equal(actual,expected)


if __name__=='__main__':
    unittest.main()
