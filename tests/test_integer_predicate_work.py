"""Integer-vector work proofs must respect masks, scope and wrapping."""
from itertools import product
import operator
import unittest
from aks.lowered_work import _predicate_truth, count_operations
from aks.lowering import Instruction as I, Value as V


def graph(start, step, limit, span, op='lt'):
    s, d, n = (V(name, 'i32') for name in ('start', 'step', 'limit'))
    size = V('size', 'i64')
    pg, out = V('pg', 'vpred'), V('out', 'vpred')
    index, bound = V('index', 'vi32'), V('bound', 'vi32')
    block = [I('constant', s, attrs={'value':start}), I('constant', d, attrs={'value':step}),
             I('constant', n, attrs={'value':limit}), I('constant', size, attrs={'value':span}),
             I('arm_predicate', pg, (size,)), I('arm_index_i32', index, (s, d)),
             I('arm_splat_i32', bound, (n,)), I('arm_integer_'+op, out, (pg, index, bound))]
    known = {ins.result: None for ins in block}
    known.update({s:(start,start), d:(step,step), n:(limit,limit), size:(span,span)})
    return block, known, {ins.result:ins for ins in block}, out


class IntegerPredicateWorkTests(unittest.TestCase):
    def test_exhaustive_index_comparisons_across_vector_lengths(self):
        proofs = {op:0 for op in ('lt','le','gt','ge','eq','ne')}
        def signed(x): return (x + 2**31) % 2**32 - 2**31
        starts = (-2**31, -3, 0, 3, 2**31-1)
        for start, step, limit, span, op in product(starts, (-2,0,1,2), (-4,0,4), (0,1,3,8), proofs):
            block, known, definitions, out = graph(start, step, limit, span, op)
            result = _predicate_truth(out, known, definitions)
            if result is None: continue
            proofs[op] += 1
            for lanes in (4,8,16,64):
                actual = any(getattr(operator,op)(signed(start+i*step), limit)
                             for i in range(min(span,lanes)))
                self.assertEqual(result, (int(actual),)*2, (start,step,limit,span,op,lanes))
        self.assertTrue(all(proofs.values()))

    def test_first_lane_false_does_not_prove_empty(self):
        _, known, definitions, out = graph(0, 1, 2, 4, 'gt')
        self.assertIsNone(_predicate_truth(out, known, definitions))
        _, known, definitions, out = graph(3, -1, 2, 4, 'lt')
        self.assertIsNone(_predicate_truth(out, known, definitions))

    def test_predicated_arithmetic_requires_covered_lanes(self):
        for arithmetic in ('add','sub','mul'):
            block, known, defs, out = graph(1, 1, 10, 4)
            pg, index, bound = defs[out].args
            other, result = V('other','vpred'), V('arithmetic','vi32')
            zero, empty = V('zero','i64'), V('empty','vpred')
            known.update({other:None, result:None, zero:(0,0), empty:None})
            defs[empty] = I('arm_predicate',empty,(zero,))
            defs[out] = I('arm_integer_ge',out,(pg,result,index))
            for mask, expected in ((other,None),(empty,None),(pg,(1,1))):
                # Subtract the vector from itself, then compare to zero.
                rhs = index if arithmetic == 'sub' else bound
                defs[result] = I('arm_integer_'+arithmetic,result,(mask,index,rhs))
                defs[out] = I('arm_integer_'+('eq' if arithmetic=='sub' else 'gt'),out,
                              (pg,result,V('zero_vector','vi32') if arithmetic=='sub' else index))
                if arithmetic=='sub':
                    z, zv = V('z','i32'), V('zero_vector','vi32')
                    known.update({z:(0,0),zv:None})
                    defs[zv] = I('arm_splat_i32',zv,(z,))
                self.assertEqual(_predicate_truth(out,known,defs),expected,(arithmetic,mask))
            defs[other] = I('arm_full_predicate',other)
            defs[result] = I('arm_integer_'+arithmetic,result,(other,index,rhs))
            self.assertEqual(_predicate_truth(out,known,defs),(1,1))

    def test_unknown_holes_cannot_establish_an_active_first_lane(self):
        _, known, defs, out = graph(0,1,10,4)
        pg = defs[out].args[0]
        del defs[pg]
        self.assertIsNone(_predicate_truth(out,known,defs))

    def test_overflow_unknown_inputs_scope_and_cycles_remain_unknown(self):
        _, known, defs, out = graph(2**31-1,1,0,4,'lt')
        self.assertIsNone(_predicate_truth(out,known,defs))
        pg,index,bound=defs[out].args
        doubled=V('doubled','vi32');known[doubled]=None
        defs[doubled]=I('arm_integer_add',doubled,(pg,index,index))
        defs[out]=I('arm_integer_lt',out,(pg,doubled,bound))
        self.assertIsNone(_predicate_truth(out,known,defs))
        defs[doubled]=I('arm_integer_add',doubled,(pg,doubled,index))
        self.assertIsNone(_predicate_truth(out,known,defs))
        _,known,defs,out=graph(0,1,10,4)
        index=defs[out].args[1]
        del known[index]
        self.assertIsNone(_predicate_truth(out,known,defs))
        known[index]=None
        defs[index]=I('arm_load',index,())
        self.assertIsNone(_predicate_truth(out,known,defs))

    def test_scalar_intervals_and_all_comparisons(self):
        for op, left, right in product(('lt','le','gt','ge','eq','ne'), ((-3,-1),(0,2),(5,7)), ((-2,0),(3,4),(6,8))):
            _,known,defs,out=graph(0,1,0,4,op)
            index,bound=defs[out].args[1:]
            start=defs[index].args[0];limit=defs[bound].args[0]
            known[start]=left;known[limit]=right
            result=_predicate_truth(out,known,defs)
            if result is None:continue
            for a,b in product(range(left[0],left[1]+1),range(right[0],right[1]+1)):
                actual=any(getattr(operator,op)(a+i,b) for i in range(4))
                self.assertEqual(result,(int(actual),)*2,(op,left,right))

    def test_counting_proves_boundary_branch_without_changing_code(self):
        from copy import deepcopy
        block,_,_,out=graph(0,1,128,16)
        flag=V('flag','bool')
        block.extend([I('arm_any',flag,(out,)),I('if',args=(flag,),body=[I('arm_load')])])
        original=deepcopy(block)
        report=count_operations(block)
        self.assertEqual(report['operations']['arm_load'],dict(lower=1,upper=1))
        self.assertEqual(report['status'],'exact')
        self.assertEqual(block,original)
