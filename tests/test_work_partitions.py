"""Affine guard partitions preserve bounds without expanding loop trip counts."""
import operator
import unittest

from aks.lowered_work import count_operations
from aks.lowering import Instruction as I,Value as V
from aks.work_partitions import partition_loop
from test_lowered_work import constant,loop


def guarded(extent, coefficient, offset, threshold, comparison='eq', dtype='i64'):
    iv=V('i','i64')
    a,ca=constant(coefficient,'a',dtype);b,cb=constant(offset,'b',dtype)
    c,cc=constant(threshold,'c',dtype)
    cast=V('cast',dtype);mul=V('mul',dtype);value=V('value',dtype);flag=V('flag','bool')
    body=[ca,cb,cc,I('cast',cast,(iv,)),I('mul',mul,(cast,a)),I('add',value,(mul,b)),
          I(comparison,flag,(value,c)),I('if',None,(flag,),{},[I('arm_mopa')])]
    return loop(extent,body)


class WorkPartitionTests(unittest.TestCase):
    def test_refining_one_loop_reserves_visits_for_its_siblings(self):
        gate = guarded(47, 1, 0, 19)
        block = [gate, *[I('arm_store') for _ in range(80)]]
        for budget in (91, 98, 110, 180):
            with self.subTest(budget=budget):
                r = count_operations(block, max_nodes=budget, _correlated_loops=False)
                self.assertIsNotNone(r['operations'])
                self.assertLessEqual(r['visited_nodes'], budget)
                self.assertEqual(r['operations']['arm_store'], dict(lower=80, upper=80))
                calls = r['operations']['arm_mopa']
                self.assertLessEqual(calls['lower'], 1)
                self.assertGreaterEqual(calls['upper'], 1)
        self.assertEqual(calls, dict(lower=1, upper=1))
        self.assertGreater(r['interval_splits'], 0)
        self.assertIsNone(count_operations(block, max_nodes=30)['operations'])

    def test_nested_partitions_bound_a_boundary_stencil_count(self):
        outer, inner = V('row', 'i64'), V('column', 'i64')
        edge, ce = constant(3, 'edge')
        left, top, halo = (V(name, 'bool') for name in ('left', 'top', 'halo'))
        width, height = 11, 13
        inside = [I('lt', left, (inner, edge)), I('or', halo, (left, top)),
                  I('if', args=(halo,), body=[I('halo_load')]), I('store')]
        body = [I('lt', top, (outer, edge)),
                I('for', attrs={'iv': inner, 'extent': width}, body=inside)]
        block = [ce, I('for', attrs={'iv': outer, 'extent': height}, body=body)]
        reference = sum(x < 3 or y < 3 for y in range(height) for x in range(width))
        for budget in (10, 16, 30, 64, 256):
            r = count_operations(block, max_nodes=budget, _correlated_loops=False)
            self.assertLessEqual(r['visited_nodes'], budget)
            self.assertEqual(r['operations']['store'], dict(lower=width*height, upper=width*height))
            v = r['operations']['halo_load']
            self.assertLessEqual(v['lower'], reference)
            self.assertGreaterEqual(v['upper'], reference)

    def test_saturated_inner_extent_counts_full_blocks_and_tail_exactly(self):
        for extent in (3, 7, 10**9):
            for tail in (1, 7, 16):
                for select in (False, True):
                    i, j = V('i', 'i64'), V('j', 'i64')
                    total, ct = constant(16*(extent-1)+tail, 'total')
                    width, cw = constant(16, 'width')
                    offset, remaining, bound = (V(n, 'i64') for n in ('offset', 'remaining', 'bound'))
                    body = [ct, cw, I('mul', offset, (i, width)), I('sub', remaining, (total, offset))]
                    if select:
                        condition = V('condition', 'bool')
                        body += [I('lt', condition, (remaining, width)),
                                 I('select', bound, (condition, remaining, width))]
                    else:
                        body.append(I('minimum', bound, (remaining, width)))
                    body.append(I('for', attrs={'iv': j, 'extent': bound}, body=[I('arm_mopa')]))
                    instruction = loop(extent, body)
                    refined = count_operations([instruction], _partition_extents=True)
                    expected = 16*(extent-1)+tail
                    self.assertEqual(refined['operations']['arm_mopa'], dict(lower=expected, upper=expected))
                    self.assertLess(refined['visited_nodes'], 80)

    def test_affine_comparison_counts_match_independent_exhaustive_execution(self):
        operations=dict(eq=operator.eq,ne=operator.ne,lt=operator.lt,le=operator.le,gt=operator.gt,ge=operator.ge)
        for extent in (2,5,9):
            for coefficient in (-3,-1,1,2):
                for offset in (-2,0,3):
                    for threshold in (-3,0,2,7):
                        for op,compare in operations.items():
                            report=count_operations([guarded(extent,coefficient,offset,threshold,op)])
                            count=report['operations'].get('arm_mopa',dict(lower=0,upper=0))
                            expected=sum(compare(coefficient*i+offset,threshold) for i in range(extent))
                            self.assertEqual(count,dict(lower=expected,upper=expected),
                                             (extent,coefficient,offset,threshold,op))

    def test_first_iteration_preparation_is_once_for_huge_loop(self):
        instruction=guarded(10**12,1,0,0)
        refined=count_operations([instruction])
        previous=count_operations([instruction],_partition_loops=False)
        self.assertEqual(refined['operations']['arm_mopa'],dict(lower=1,upper=1))
        self.assertEqual(previous['operations']['arm_mopa'],dict(lower=0,upper=10**12))
        self.assertEqual(refined['interval_splits'],1)
        self.assertLess(refined['visited_nodes'],30)
        self.assertLess(refined['partition_scan_nodes'],30)

    def test_nested_and_multiple_guards_stay_bounded(self):
        outer=V('i','i64');inner=V('j','i64')
        zero,c0=constant(0,'zero');one,c1=constant(1,'one')
        first=V('first','bool');later=V('later','bool');both=V('both','bool')
        nested=I('for',None,(),{'iv':inner,'extent':5},[
            I('gt',later,(inner,one)),I('logical_and',both,(first,later)),
            I('if',None,(both,),{},[I('arm_mopa')])])
        report=count_operations([c0,c1,loop(11,[I('eq',first,(outer,zero)),nested])])
        self.assertEqual(report['operations']['arm_mopa'],dict(lower=3,upper=3))
        self.assertLess(report['visited_nodes'],100)

    def test_overflow_and_scan_limits_do_not_invent_partitions(self):
        instruction=guarded(2**31+1,1,0,0,dtype='i32')
        ranges,_=partition_loop(instruction,{},2**31+1,budget=100)
        self.assertEqual(ranges,((0,2**31+1),))
        instruction=guarded(17,1,0,0)
        ranges,visited=partition_loop(instruction,{},17,budget=2)
        self.assertEqual(ranges,((0,17),))
        self.assertEqual(visited,2)
        self.assertEqual(partition_loop(instruction,{},17,budget=100,max_cuts=0)[0],((0,17),))

    def test_partial_partition_keeps_all_iterations(self):
        i=V('i','i64');body=[]
        for index in (0,2,4,6,8):
            n,cn=constant(index,'n'+str(index));flag=V('f'+str(index),'bool')
            body.extend([cn,I('eq',flag,(i,n)),I('if',None,(flag,),{},[I('arm_mopa')])])
        instruction=loop(10,body)
        ranges,_=partition_loop(instruction,{},10,budget=100)
        self.assertLessEqual(len(ranges),4)
        self.assertEqual([i for start,stop in ranges for i in range(start,stop)],list(range(10)))
        value=count_operations([instruction])['operations']['arm_mopa']
        self.assertLessEqual(value['lower'],5)
        self.assertGreaterEqual(value['upper'],5)

    def test_excessive_nesting_falls_back_without_recursion_failure(self):
        body=[I('arm_mopa')]
        for _ in range(80): body=[I('arm_stream',body=body)]
        instruction=loop(10,body)
        ranges,visited=partition_loop(instruction,{},10,budget=20000)
        self.assertEqual(ranges,((0,10),))
        self.assertLess(visited,100)

    def test_cut_ancestry_survives_unknown_vector_and_scalar_operations(self):
        i,j=V('i','i64'),V('j','i64')
        cap,cc=constant(7,'cap');width,cw=constant(3,'width')
        remaining,clamped=V('remaining','i64'),V('clamped','i64')
        vector,extent=V('vector','vf32'),V('extent','i64')
        body=[cc,cw,I('sub',remaining,(cap,i)),I('minimum',clamped,(remaining,width)),
              I('arm_unknown_vector',vector,(clamped,)),I('unknown_scalar',extent,(vector,)),
              I('for',attrs={'iv':j,'extent':extent},body=[I('arm_mopa')])]
        ranges,visited=partition_loop(loop(10,body),{},10,budget=100,include_extents=True)
        self.assertEqual(ranges,((0,4),(4,5),(5,10)))
        self.assertEqual(visited,8)
        self.assertEqual(partition_loop(loop(10,body),{},10,budget=100)[0],((0,10),))

    def test_empty_facts_shadow_outer_facts_without_leaking_across_regions(self):
        i,j=V('i','i64'),V('j','i64')
        zero,cz=constant(0,'zero')
        flag=V('flag','bool')
        # Reusing a Value in a nested scope must clear its inherited affine
        # fact locally, while preserving the enclosing scope after return.
        nested=I('for',attrs={'iv':j,'extent':3},body=[
            I('unknown',i),I('eq',flag,(i,zero)),I('if',args=(flag,),body=[I('arm_mopa')])])
        body=[cz,nested,I('eq',flag,(i,zero)),I('if',args=(flag,),body=[I('arm_mopa')])]
        ranges,_=partition_loop(loop(7,body),{},7,budget=100)
        self.assertEqual(ranges,((0,1),(1,7)))
        unknown=[cz,I('unknown',i),I('eq',flag,(i,zero)),I('if',args=(flag,),body=[I('arm_mopa')])]
        self.assertEqual(partition_loop(loop(7,unknown),{},7,budget=100)[0],((0,7),))
