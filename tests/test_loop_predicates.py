"""Exercise loop guards with wrapping indices and masked reductions on LX2."""
from dataclasses import replace
import unittest
import os
import numpy as np
from aks import Kernel, Schedule, input_tensor
from aks.lowering import Instruction, LoopProgram, Value
from aks.loop_predicates import lower, walk


def fixture(factor=4, extent=8, comparison='lt'):
    x = input_tensor('values', (3,), 'i32')
    kernel = Kernel('versioned_mask', x.sum().broadcast_to((16,)))
    setup, inner = [], []

    def emit(block, name, op, dtype, *args, **attrs):
        result = Value(name, dtype)
        block.append(Instruction(op, result, args, attrs))
        return result

    indices = [emit(setup, 'idx'+str(i), 'constant', 'i64', value=i) for i in range(3)]
    offset, bound, count = [emit(setup, 'input'+str(i), 'load', 'i32', index, input=0)
                            for i,index in enumerate(indices)]
    wide = emit(setup, 'count64', 'cast', 'i64', count)
    pg = emit(setup, 'pg', 'arm_predicate', 'vpred', wide)
    full = emit(setup, 'full', 'arm_full_predicate', 'vpred')
    empty = emit(setup, 'empty', 'arm_predicate', 'vpred', indices[0])
    zero = emit(setup, 'zero', 'constant', 'i32', value=0)
    one = emit(setup, 'one', 'constant', 'i32', value=1)
    zero_vector = emit(setup, 'zeros', 'arm_splat_i32', 'vi32', zero)
    ones = emit(setup, 'ones', 'arm_splat_i32', 'vi32', one)
    iv, acc, result = Value('iv','i64'), Value('acc','vi32'), Value('result','vi32')
    multiplier = emit(inner, 'factor', 'constant', 'i64', value=factor)
    raw = emit(inner, 'raw', 'mul', 'i64', iv, multiplier)
    small = emit(inner, 'small', 'cast', 'i32', raw)
    row = emit(inner, 'row', 'add', 'i32', small, offset)
    row2 = emit(inner, 'row2', 'add', 'i32', row, one)
    c1 = emit(inner, 'c1', comparison, 'bool', row, bound)
    c2 = emit(inner, 'c2', comparison, 'bool', row2, bound)
    p1 = emit(inner, 'p1', 'select', 'vpred', c1, pg, empty)
    p2 = emit(inner, 'p2', 'select', 'vpred', c2, pg, empty)
    v1 = emit(inner, 'v1', 'arm_integer_select', 'vi32', full, p1, ones, zero_vector)
    v2 = emit(inner, 'v2', 'arm_integer_select', 'vi32', full, p2, ones, zero_vector)
    update = emit(inner, 'add1', 'arm_integer_add', 'vi32', full, acc, v1)
    update = emit(inner, 'add2', 'arm_integer_add', 'vi32', full, update, v2)
    loop = Instruction('reduce_group', args=(update,),
        attrs={'iv':iv, 'extent':extent, 'accs':(acc,), 'results':(result,), 'initials':(zero_vector,)}, body=inner)
    body = [loop, Instruction('arm_store_i32', args=(full, indices[0], result), attrs={'output':0})]
    return LoopProgram(kernel, Schedule(matrix_engine='sve',tile=(1,16,1)), body, 1, setup=setup, sve_bits=512)


class LoopPredicateTests(unittest.TestCase):
    def test_intervals_and_codegen(self):
        from aks.arm_codegen import VectorLLVMEmitter, VectorCEmitter
        from llvmlite import binding
        for factor in (4, -3):
            original = fixture(factor)
            changed = lower(original)
            self.assertIsNot(changed, original)
            self.assertEqual(sum('bounded_loop_guards' in i.attrs for i in walk(changed.body)), 1)
            self.assertIs(lower(changed), changed)
            binding.parse_assembly(VectorLLVMEmitter().emit(changed)).verify()
            VectorCEmitter().emit(changed)
        for extent in (0,1,3):
            original = fixture(extent=extent)
            self.assertIs(lower(original), original)

    def test_nonaffine_loop_condition_is_not_versioned(self):
        original = fixture()
        loop = original.body[0]
        inner = [replace(i, args=(loop.attrs['iv'],loop.attrs['iv'])) if i.result == Value('raw','i64') else i
                 for i in loop.body]
        original = replace(original, body=[replace(loop,body=inner), *original.body[1:]])
        self.assertIs(lower(original), original)

    def test_preparation_indices_and_branch_boundaries(self):
        from aks.preparation import PreparationRegion, validate_preparations
        from aks.arm_codegen import VectorLLVMEmitter
        from llvmlite import binding
        original = fixture()
        loop = original.body[0]
        loop = replace(loop, args=(), body=loop.body[:-2],
                       attrs={**loop.attrs, 'accs':(), 'results':(), 'initials':()})
        setup = [*original.setup, loop]
        region = PreparationRegion(original.kernel.inputs[0],0,0,0,len(setup),())
        preparation = replace(original, setup=setup, body=[],
                              preparations=(region,), allocations=((0,0,True),))
        validate_preparations(preparation)
        changed = lower(preparation)
        self.assertEqual(changed.preparations[0].stop,len(changed.setup))
        validate_preparations(changed)
        binding.parse_assembly(VectorLLVMEmitter().emit(changed)).verify()
        flag = Value('flag','bool')
        body = [Instruction('constant', flag, attrs={'value':True}),
                Instruction('if',args=(flag,),body=original.body)]
        branch = lower(replace(original,body=body))
        self.assertEqual(sum('bounded_loop_guards' in i.attrs for i in walk(branch.body)),1)
        binding.parse_assembly(VectorLLVMEmitter().emit(branch)).verify()

    @unittest.skipUnless(os.environ.get("AKS_NATIVE_TESTS") == "1", "scheduled LX2 required")
    def test_native_fast_tail_overflow_and_empty_masks(self):
        from test_atomic_memory import host_function
        from test_source_memory import invoke_program
        for factor,comparison in ((4,'lt'),(-3,'le'),(4,'gt'),(-3,'ge'),(1<<30,'lt')):
            original = fixture(factor,comparison=comparison)
            changed = lower(original)
            for backend in ('llvm','c'):
                with host_function(changed, backend) as fn:
                    fn.workspace_owner = np.empty(1,'u1')
                    for offset in (-2147483648,-2147483640,-40,0,8,2147483640,2147483647):
                        for bound in (-2147483648,-2,0,15,40,2147483647):
                            for mask in (0,1,7,16,17):
                                _, outputs = invoke_program(fn, changed.kernel,
                                    {'values':np.array([offset,bound,mask],'i4')})
                                count = 0
                                for iv in range(8):
                                    for extra in (0,1):
                                        wrapped = ((iv*factor+offset+extra+2**31) % 2**32)-2**31
                                        count += {'lt':wrapped < bound, 'le':wrapped <= bound,
                                                  'gt':wrapped > bound, 'ge':wrapped >= bound}[comparison]
                                expected = np.where(np.arange(16)<mask,count,0).astype('i4')
                                np.testing.assert_array_equal(outputs[0],expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
