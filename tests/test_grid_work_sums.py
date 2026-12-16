"""Cartesian work bounds checked against explicit small-grid execution."""
from collections import Counter
from copy import deepcopy
from itertools import product
import operator
from types import SimpleNamespace
import unittest

from aks.lowered_work import program_work,grid_work
from aks.lowering import Instruction as I,Value as V
from test_lowered_work import constant,loop


def fixture(names,body):
    return SimpleNamespace(kernel=SimpleNamespace(inputs=tuple(
        SimpleNamespace(attr=lambda key,name=name:name) for name in names)),setup=(),body=body)

def execute(body,inputs):
    counts=Counter()
    ops=dict(add=operator.add,sub=operator.sub,mul=operator.mul,lt=operator.lt,
             gt=operator.gt,eq=operator.eq,minimum=min,maximum=max,
             idiv=operator.floordiv,rem=operator.mod)
    def walk(block,state):
        state=dict(state)
        for ins in block:
            counts[ins.op]+=1
            if ins.op=='constant':state[ins.result]=ins.attrs['value']
            elif ins.op=='load':state[ins.result]=inputs[ins.attrs['input']]
            elif ins.op=='cast':state[ins.result]=state[ins.args[0]]
            elif ins.op in ops:state[ins.result]=ops[ins.op](*(state[v] for v in ins.args))
            elif ins.op=='select':state[ins.result]=state[ins.args[1] if state[ins.args[0]] else ins.args[2]]
            elif ins.op=='for':
                extent=ins.attrs['extent'];extent=extent if type(extent) is int else state[extent]
                for index in range(max(0,extent)):walk(ins.body,{**state,ins.attrs['iv']:index})
            elif ins.op=='if':
                if state[ins.args[0]]:walk(ins.body,state)
            elif ins.op in ('arm_stream','arm_tile'):walk(ins.body,state)
        return state
    walk(body,{})
    return counts


class GridWorkSumTests(unittest.TestCase):
    def test_two_axes_correlated_loops_equal_exhaustive_execution(self):
        zero,c0=constant(0,'zero');a,b,n=(V(x,'i64') for x in ('a','b','n'))
        body=[c0,I('load',a,(zero,),{'input':0}),I('load',b,(zero,),{'input':1}),
              I('add',n,(a,b)),loop(n,[I('arm_mopa')])]
        p=fixture(('_aks_grid_id_0','_aks_grid_id_1'),body)
        for grid in ((2,3),(4,5),(1,6)):
            expected=Counter()
            for coords in product(*(range(n) for n in grid)):expected.update(execute(body,coords))
            actual=program_work(p,grid=grid,invocations=grid[0]*grid[1])
            self.assertEqual(actual['operations'],{k:dict(lower=v,upper=v) for k,v in expected.items()})
    def test_tail_threshold_is_summed_not_repeated_worst_case(self):
        zero,c0=constant(0,'zero');grain,cg=constant(16,'grain');size,cs=constant(35,'size')
        a,offset,left,tail=(V(x,'i64') for x in ('a','offset','left','tail'))
        body=[c0,cg,cs,I('load',a,(zero,),{'input':0}),I('mul',offset,(a,grain)),
              I('sub',left,(size,offset)),I('minimum',tail,(grain,left)),
              loop(tail,[I('arm_za_read')])]
        p=fixture(('_aks_grid_id_0',),body)
        actual=program_work(p,grid=(3,),invocations=3)
        self.assertEqual(actual['operations']['arm_za_read'],dict(lower=35,upper=35))
        self.assertEqual(actual['operations']['load'],dict(lower=3,upper=3))
        self.assertNotIn('cast',actual['operations'])
    def test_huge_coordinate_domain_is_not_enumerated(self):
        zero,c0=constant(0,'zero');a=V('a','i64')
        p=fixture(('_aks_grid_id_0',),[c0,I('load',a,(zero,),{'input':0}),loop(a,[I('arm_mopa')])])
        n=10**12
        report=program_work(p,grid=(n,),invocations=n)
        self.assertEqual(report['operations']['arm_mopa'],dict(lower=n*(n-1)//2,upper=n*(n-1)//2))
        self.assertLess(report['coordinate_sum']['visited_nodes'],100)
    def test_shared_preparation_uses_original_axes_and_iteration(self):
        zero,c0=constant(0,'zero');a,b,n=(V(x,'i64') for x in ('a','b','n'))
        p=fixture(('_aks_grid_id_1','_aks_shared_iteration'),[
            c0,I('load',a,(zero,),{'input':0}),I('load',b,(zero,),{'input':1}),
            I('add',n,(a,b)),loop(n,[I('arm_mopa')])])
        shared=SimpleNamespace(reads=[SimpleNamespace(axes=(1,),grid=(3,4),iteration=True)],
                               preparations=[p],computation=fixture((),[I('arm_za_read')]))
        report=grid_work(None,None,None,None,shared,None,'c',(17,3))
        self.assertEqual(report['stages'][0]['operations']['arm_mopa'],dict(lower=30,upper=30))
        self.assertEqual(report['stages'][1]['operations']['arm_za_read'],dict(lower=51,upper=51))
    def test_absent_axes_repeat_work_and_partial_domains_keep_bounds(self):
        zero,c0=constant(0,'zero');a=V('a','i64')
        p=fixture(('_aks_grid_id_1',),[c0,I('load',a,(zero,),{'input':0}),loop(a,[I('arm_mopa')])])
        self.assertEqual(program_work(p,grid=(7,4),invocations=28)['operations']['arm_mopa'],
                         dict(lower=42,upper=42))
        self.assertEqual(program_work(p,grid=(7,4),invocations=5)['operations']['arm_mopa'],
                         dict(lower=0,upper=15))
    def test_tensor_contents_and_overflow_do_not_become_known(self):
        zero,c0=constant(0,'zero');a=V('a','i32')
        body=[c0,I('load',a,(zero,),{'input':0}),loop(a,[I('arm_mopa')])]
        p=fixture(('tensor_data',),body)
        self.assertIsNone(program_work(p,grid=(4,),invocations=4)['operations']['arm_mopa']['upper'])
        p=fixture(('_aks_grid_id_0',),body)
        self.assertIsNone(program_work(p,grid=(2**32,),invocations=2**32)['operations']['arm_mopa']['upper'])
    def test_source_program_is_unchanged_and_synthetic_names_cannot_collide(self):
        zero,c0=constant(0,'_aks_work_coordinate_0');a=V('a','i64')
        body=[c0,I('load',a,(zero,),{'input':0}),loop(a,[I('arm_mopa')])]
        p=fixture(('_aks_grid_id_0',),body);saved=deepcopy(body)
        result=program_work(p,grid=(5,),invocations=5)
        self.assertEqual(result['operations']['arm_mopa'],dict(lower=10,upper=10))
        self.assertEqual(p.body,saved)
    def test_coordinate_scan_budget_falls_back(self):
        from aks.work_grid import sum_coordinate_work
        zero,c0=constant(0,'zero');a=V('a','i64')
        body=[c0,I('load',a,(zero,),{'input':0}),loop(a,[I('arm_mopa')])]
        p=fixture(('_aks_grid_id_0',),body)
        for limit in (1,2):
            self.assertIsNone(sum_coordinate_work(p,{'_aks_grid_id_0':4},
                invocations=4,scalar_inputs={0:(0,3)},max_nodes=limit))
        deep=[I('arm_mopa')]
        for _ in range(70):deep=[I('arm_stream',body=deep)]
        p=fixture(('_aks_grid_id_0',),body+deep)
        self.assertIsNone(program_work(p,grid=(4,),invocations=4)['operations'])

    def test_invalid_complete_domain_is_rejected(self):
        p=fixture((),[I('arm_mopa')])
        for domain in ({'tensor_data':2},{'_aks_grid_id_0':True},{'_aks_grid_id_0':3},{0:2},{'_aks_grid_id_0':'2'}):
            with self.assertRaises(ValueError):program_work(p,invocations=2,coordinate_domain=domain)

if __name__=='__main__':unittest.main()
