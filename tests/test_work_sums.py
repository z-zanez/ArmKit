"""Correlated loop work is summed exactly without runtime-size expansion."""
from collections import Counter
import operator
import random
import unittest
from unittest.mock import patch

from aks.lowered_work import count_operations
from aks.lowering import Instruction as I, Value as V
from test_lowered_work import constant,loop


def execute(block):
    """Independent scalar interpreter; count every reached IR instruction."""
    counts=Counter()
    functions=dict(add=operator.add,sub=operator.sub,mul=operator.mul,
                   idiv=operator.floordiv,rem=operator.mod,lt=operator.lt,
                   eq=operator.eq,gt=operator.gt,minimum=min,maximum=max)
    def walk(body,state):
        state=dict(state)
        for ins in body:
            counts[ins.op]+=1
            if ins.op=='constant':state[ins.result]=ins.attrs['value']
            elif ins.op in functions:state[ins.result]=functions[ins.op](*(state[v] for v in ins.args))
            elif ins.op=='cast':state[ins.result]=state[ins.args[0]]
            elif ins.op=='for':
                n=ins.attrs['extent'];n=n if type(n) is int else state[n]
                for index in range(max(0,n)):
                    walk(ins.body,{**state,ins.attrs['iv']:index})
            elif ins.op=='if':
                if state[ins.args[0]]:walk(ins.body,state)
            elif ins.op in ('arm_stream','arm_tile'):walk(ins.body,state)
        return state
    walk(block,{})
    return {name:dict(lower=n,upper=n) for name,n in sorted(counts.items()) if n}


def affine_nested(n,a,b,c=0):
    i,j=V('i','i64'),V('j','i64')
    ca,ia=constant(a,'a');cb,ib=constant(b,'b');cc,ic=constant(c,'c')
    x,y,z=V('x','i64'),V('y','i64'),V('z','i64')
    body=[ia,ib,ic,I('mul',x,(i,ca)),I('add',y,(x,cb)),
          loop(y,[I('add',z,(j,cc)),loop(z,[I('arm_mopa'),I('arm_za_read')],name='k')],name='j')]
    return [loop(n,body)]


def dsl_graph(n,dependent=False):
    from aks import Kernel,for_loop,input_tensor
    x=input_tensor('x',(16,16));a=input_tensor('a',(16,16));b=input_tensor('b',(16,16))
    def outer(i,state,a,b):
        return for_loop(i,state,lambda j,s,a,b:s@b if dependent else s+a@b,captures=(a,b))
    return Kernel('correlated_work',for_loop(n,x,outer,captures=(a,b)))


class WorkSumTests(unittest.TestCase):
    def test_guarded_correlated_domains_match_execution(self):
        i,j=V('i','i64'),V('j','i64')
        zero,c0=constant(0,'zero');two,c2=constant(2,'two')
        size=V('size','i64');first=V('first','bool');active=V('active','bool')
        for n in (2,3,9,17):
            block=[c0,c2,loop(n,[I('gt',active,(i,zero)),
                I('if',args=(active,),body=[I('arm_za_read')]),
                I('add',size,(i,two)),loop(size,[I('eq',first,(j,zero)),
                    I('if',args=(first,),body=[I('prepare')]),I('arm_mopa')],name='j')])]
            report=count_operations(block)
            if n>2:self.assertGreater(report['correlated_loops'],0)
            self.assertEqual(report['operations'],execute(block))

    def test_small_scan_budget_retains_the_correlated_matrix_count(self):
        from aks.work_sums import correlated_loop
        i = V('i', 'i64')
        one, constant_one = constant(1, 'one')
        extent, first = V('extent', 'i64'), V('first', 'bool')
        for length in (7, 17):
            block = loop(length, [
                constant_one, I('add', extent, (i, one)), I('lt', first, (i, one)),
                I('if', args=(first,), body=[I('setup')]),
                loop(extent, [I('arm_mopa')], name='j'),
                *[I('store') for _ in range(40)]])
            expected = execute([block])
            for budget in (52, 75, 256):
                counts, visited = correlated_loop(block, {}, budget=budget)
                self.assertLessEqual(visited, budget)
                self.assertIsNotNone(counts)
                for name in ('arm_mopa', 'store'):
                    self.assertEqual(counts[name], expected[name]['lower'])
                self.assertEqual(counts['arm_mopa'], length * (length + 1) // 2)

    def test_normal_dsl_counts_tighten_without_changing_emission(self):
        from aks import Schedule
        from aks.compilation_reuse import arm_program
        from aks.za_export import fold
        from test_auto_schedule import TARGET,offline_compiler
        from aks.lowered_work import program_work
        compiler=offline_compiler();schedule=Schedule(matrix_engine='sme',tile=(16,16,1))
        for dependent in (False,True):
            graph=dsl_graph(7,dependent)
            program=arm_program(compiler,graph,'c',schedule,TARGET)
            report=program_work(program)
            with patch('aks.work_sums.correlated_loop',return_value=(None,0)):
                old=program_work(program)
                original={backend:compiler._source(graph,backend,schedule,TARGET)[0] for backend in ('c','llvm')}
            expected=16*(21 if dependent else 6)
            if not dependent:
                self.assertGreater(report['correlated_loops'],0)
                self.assertEqual(report['operations']['arm_mopa'],dict(lower=expected,upper=expected))
                emitted=program_work(fold(program))['operations']
                self.assertEqual(emitted['arm_za_read'],dict(lower=672,upper=672))
                self.assertEqual(emitted['arm_za_workspace_store_horizontal'],dict(lower=96,upper=96))
            else:
                # State-dependent packing still has unresolved layout branches.
                # Retain honest bounds until those alternatives can be summed.
                self.assertLessEqual(report['operations']['arm_mopa']['lower'],expected)
                self.assertGreaterEqual(report['operations']['arm_mopa']['upper'],expected)
            self.assertLess(old['operations']['arm_mopa']['lower'],expected)
            self.assertGreater(old['operations']['arm_mopa']['upper'],expected)
            for backend in original:
                self.assertEqual(original[backend],compiler._source(graph,backend,schedule,TARGET)[0])

    def test_triangular_nested_counts_equal_independent_execution(self):
        rng=random.Random(261104)
        for _ in range(100):
            n=rng.randrange(1,10);a=rng.randrange(-2,4)
            b=max(0,-a*(n-1))+rng.randrange(1,5);c=rng.randrange(0,4)
            block=affine_nested(n,a,b,c)
            report=count_operations(block)
            self.assertEqual(report['operations'],execute(block),(n,a,b,c))
            if a and n>1:self.assertGreater(report['correlated_loops'],0)

    def test_huge_domains_are_closed_form_and_tighten_old_bounds(self):
        n=10**12;i=V('i','i64')
        block=[loop(n,[loop(i,[I('arm_mopa')],name='j')])]
        result=count_operations(block)
        old=count_operations(block,_correlated_loops=False)
        expected=n*(n-1)//2
        self.assertEqual(result['operations']['arm_mopa'],dict(lower=expected,upper=expected))
        self.assertEqual(old['operations']['arm_mopa'],dict(lower=0,upper=2*expected))
        self.assertLess(result['correlated_scan_nodes'],10)
        self.assertLess(result['visited_nodes'],10)

    def test_affine_quotient_fixed_remainder_and_cast(self):
        i=V('i','i64');four,c4=constant(4,'four');seven,c7=constant(7,'seven')
        x,y,q,cast=(V(name,'i64') for name in ('x','y','q','cast'))
        body=[c4,c7,I('mul',x,(i,four)),I('add',y,(x,seven)),
              I('idiv',q,(y,four)),I('cast',cast,(q,)),loop(cast,[I('arm_mopa')],name='j')]
        self.assertEqual(count_operations([loop(12,body)])['operations'],execute([loop(12,body)]))

    def test_correlated_comparison_and_classified_counts(self):
        i=V('i','i64');zero,c0=constant(0,'zero');x=V('x','i64');flag=V('flag','bool')
        body=[c0,I('sub',x,(i,i)),I('eq',flag,(x,zero)),
              I('if',args=(flag,),body=[loop(i,[I('arm_mopa')],name='j')])]
        result=count_operations([loop(20,body)],count_key=lambda ins:'matrix' if ins.op=='arm_mopa' else None)
        self.assertEqual(result['operations'],dict(matrix=dict(lower=190,upper=190)))

    def test_unknown_data_clamps_overflow_and_control_keep_bounds(self):
        i=V('i','i64');unknown=V('unknown','i64')
        narrow=V('narrow','i32');n=2**31+1
        cases=[
            [loop(7,[loop(unknown,[I('arm_mopa')],name='j')])],
            [loop(n,[I('cast',narrow,(i,)),loop(narrow,[I('arm_mopa')],name='j')])],
            [loop(7,[I('while',body=[loop(i,[I('arm_mopa')],name='j')])])],
        ]
        for block in cases:
            new=count_operations(block);old=count_operations(block,_correlated_loops=False)
            self.assertEqual(new['operations'],old['operations'])
        block=affine_nested(7,1,-3)
        new=count_operations(block);exact=execute(block)
        for op,value in exact.items():
            self.assertLessEqual(new['operations'][op]['lower'],value['lower'])
            self.assertGreaterEqual(new['operations'][op]['upper'],value['upper'])

    def test_budgets_and_zero_work_do_not_expand(self):
        i=V('i','i64');block=[loop(10**9,[loop(i,[I('arm_mopa')],name='j')])]
        for budget in (1,2,3,20):
            record=count_operations(block,max_nodes=budget)
            if record['operations'] is not None:
                self.assertLessEqual(record['correlated_scan_nodes'],budget)
        block=[loop(0,[I('while')]),loop(1,[loop(i,[I('while')],name='j')])]
        self.assertEqual(count_operations(block)['operations'],{'for':dict(lower=3,upper=3)})


if __name__=='__main__':unittest.main()
