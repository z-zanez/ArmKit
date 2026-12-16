"""Branch-local work facts enclose every feasible scalar execution."""
from contextlib import contextmanager
import itertools
import operator
import unittest
from unittest.mock import patch
from aks import lowered_work as work
from aks.lowering import Instruction as I, Value as V
from test_lowered_work import constant,loop

@contextmanager
def preceding():
    with patch.object(work,'_branch_facts',side_effect=lambda condition,truth,known,definitions:known):
        yield

class BranchWorkTests(unittest.TestCase):
    def test_comparisons_enclose_exhaustive_feasible_values(self):
        a,b,p=V('a','i32'),V('b','i32'),V('p','bool')
        intervals=[(lo,hi) for lo in range(-3,4) for hi in range(lo,4)]
        for name,calculate in dict(lt=operator.lt,le=operator.le,gt=operator.gt,
                                  ge=operator.ge,eq=operator.eq,ne=operator.ne).items():
            definitions={p:I(name,p,(a,b))}
            for left,right,truth in itertools.product(intervals,intervals,(False,True)):
                known={a:left,b:right,p:(0,1)}
                facts=work._branch_facts(p,truth,known,definitions)
                self.assertEqual(known,{a:left,b:right,p:(0,1)})
                for x,y in itertools.product(range(left[0],left[1]+1),range(right[0],right[1]+1)):
                    if calculate(x,y)!=truth:continue
                    for value,actual in ((a,x),(b,y)):
                        self.assertLessEqual(facts[value][0],actual)
                        self.assertGreaterEqual(facts[value][1],actual)

    def test_branch_bounds_results_and_no_scope_leak(self):
        offset,zero=constant(0,'offset')
        limit,climit=constant(8,'limit','i32')
        a,p,w,result=V('a','i32'),V('p','bool'),V('w','i64'),V('result','i64')
        base=[zero,climit,I('load',a,(offset,),{'input':0}),I('lt',p,(a,limit))]
        arm=[I('cast',w,(a,)),loop(w,[I('arm_mopa')])]
        branch=I('if',args=(p,),body=arm)
        block=[*base,branch,loop(a,[I('arm_load')])]
        with preceding():old=work.count_operations(block,scalar_inputs={0:(0,99)})
        new=work.count_operations(block,scalar_inputs={0:(0,99)})
        self.assertEqual(old['operations']['arm_mopa'],dict(lower=0,upper=99))
        self.assertEqual(new['operations']['arm_mopa'],dict(lower=0,upper=7))
        self.assertEqual(new['operations']['arm_load'],dict(lower=0,upper=99))
        branch=I('if_value',result,(p,w,offset),body=[I('cast',w,(a,))])
        counts=work.count_operations([*base,branch,loop(result,[I('arm_mopa')])],
                                     scalar_inputs={0:(0,99)})
        self.assertEqual(counts['operations']['arm_mopa'],dict(lower=0,upper=7))

    def test_boolean_ancestry_and_branch_truth(self):
        a,upper,lower=V('a','i32'),V('upper','i32'),V('lower','i32')
        p,q,both,neither=tuple(V(n,'bool') for n in ('p','q','both','neither'))
        definitions={p:I('lt',p,(a,upper)),q:I('ge',q,(a,lower)),
            both:I('logical_and',both,(p,q)),neither:I('logical_not',neither,(both,))}
        known={a:(-10,20),upper:(8,8),lower:(3,3)}
        facts=work._branch_facts(neither,False,known,definitions)
        self.assertEqual(facts[a],(3,7))
        self.assertEqual(facts[p],(1,1));self.assertEqual(facts[q],(1,1))
        for name in ('and','logical_and','or','logical_or'):
            flag=V('flag','bool');definitions[flag]=I(name,flag,(p,q))
            truth=name in ('and','logical_and')
            facts=work._branch_facts(flag,truth,known,definitions)
            for value in range(-10,21):
                expected=(value<8 and value>=3) if truth else (value<8 or value>=3)
                if expected!=truth:continue
                self.assertLessEqual(facts[a][0],value);self.assertGreaterEqual(facts[a][1],value)
        branch=I('if',args=(p,),body=[I('if_values',args=(p,),attrs={'results':(),'then_count':1},
            body=[I('arm_mopa'),*([I('arm_load')]*9)])])
        result=work.count_operations([branch])['operations']
        self.assertNotIn('arm_load',result)
        self.assertEqual(result['arm_mopa'],dict(lower=0,upper=1))

    def test_unknowns_budget_extremes_and_nonboolean_conditions(self):
        a,b,p=V('a','i32'),V('b','i32'),V('p','bool')
        definitions={p:I('lt',p,(a,b))}
        known={a:None,b:(8,8)}
        self.assertIsNone(work._branch_facts(p,True,known,definitions)[a])
        for truth in (False,True):
            facts=work._branch_facts(p,truth,{a:(-2**31,2**31-1),b:(-2**31,-2**31)},definitions)
            for span in facts.values():
                self.assertIsNotNone(work._fit(span,'i64'))
        original={a:(2,9)}
        self.assertEqual(work._branch_facts(a,True,original,{}),original)
        chain=[V('p'+str(i),'bool') for i in range(100)]
        definitions={chain[i]:I('logical_not',chain[i],(chain[i+1],)) for i in range(99)}
        facts=work._branch_facts(chain[0],True,{},definitions)
        self.assertEqual(len(facts),64)

    def test_local_definition_cannot_replace_outer_condition(self):
        offset,zero=constant(0,'offset')
        limit,climit=constant(8,'limit','i32')
        a,p,q,flag=V('a','i32'),V('p','bool'),V('q','bool'),V('flag','bool')
        base=[zero,climit,I('load',a,(offset,),{'input':0}),I('lt',p,(a,limit))]
        shadow=I('if',args=(flag,),body=[I('gt',p,(a,limit))])
        consumer=I('if',args=(p,),body=[
            I('lt',q,(a,limit)),I('if',args=(q,),body=[I('arm_mopa')])])
        counted=work.count_operations([*base,shadow,consumer],scalar_inputs={0:(0,99)})
        self.assertEqual(counted['operations']['arm_mopa'],dict(lower=0,upper=1))
        # The condition is recomputed each loop iteration, not inherited from
        # a prior visit's more specific interval or local definition.
        i=V('i','i64')
        repeated=[loop(99,[I('lt',p,(i,limit)),shadow,consumer])]
        counted=work.count_operations([*base,*repeated],scalar_inputs={0:(0,99)},
                                      _partition_loops=False,_correlated_loops=False)
        self.assertGreaterEqual(counted['operations']['arm_mopa']['upper'],8)

    def test_subset_lower_bounds_can_be_stronger_than_total(self):
        from copy import deepcopy
        from aks import preparation_work as prep,typed_execution_work as typed
        raw=dict(status='bounded',operations={
            'add':dict(lower=0,upper=10),
            prep.PREFIX+'add':dict(lower=2,upper=4),
            typed.PREFIX+'scalar_integer:add':dict(lower=2,upper=4)})
        stage=prep.separate(typed.separate(raw))
        report=dict(operations=stage['operations'],stages=[stage],
            operand_preparation=prep.aggregate([stage]),typed_execution=typed.aggregate([stage]))
        saved=deepcopy(report)
        self.assertEqual(prep.validate(report),dict(operand_preparation_leaf_work=4))
        self.assertEqual(typed.validate(report),dict(scalar_integer_work=4,predicate_work=0))
        self.assertEqual(report,saved)
        for kind,validate in (('operand_preparation',prep.validate),('typed_execution',typed.validate)):
            bad=deepcopy(report)
            counts=bad[kind]['operations']
            if kind=='typed_execution':counts=counts['scalar_integer']
            counts['add']=dict(lower=11,upper=11)
            with self.assertRaises(ValueError):validate(bad)

if __name__=='__main__':unittest.main()
