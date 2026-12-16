"""Uncertain branches cannot discard independently proved operation counts."""
import unittest
from aks.lowered_work import count_operations
from aks.lowering import Instruction as I,Value as V
from test_lowered_work import constant,loop
from test_work_sums import execute

class PartialWorkSumTests(unittest.TestCase):
    def test_unknown_branch_preserves_exact_matrix_sum(self):
        flag=V('flag','bool');i=V('i','i64')
        body=[loop(7,[loop(i,[I('if',args=(flag,),body=[I('arm_fexpa')]),I('arm_mopa')],name='j')])]
        result=count_operations(body)['operations']
        self.assertEqual(result['arm_mopa'],dict(lower=21,upper=21))
        self.assertLessEqual(result['arm_fexpa']['lower'],0)
        self.assertGreaterEqual(result['arm_fexpa']['upper'],21)
        for value in (False,True):
            _,definition=constant(value,'flag','bool')
            actual=execute([definition,*body])
            for name in ('arm_mopa','arm_fexpa'):
                n=actual.get(name,dict(lower=0))['lower']
                self.assertLessEqual(result[name]['lower'],n)
                self.assertGreaterEqual(result[name]['upper'],n)
    def test_equal_branch_work_is_exact_without_assuming_branch_value(self):
        flag=V('flag','bool');i=V('i','i64')
        branch=I('if_values',args=(flag,),attrs={'then_count':1,'results':()},
                 body=[I('arm_mopa'),I('arm_mopa')])
        result=count_operations([loop(13,[loop(i,[branch],name='j')])])['operations']
        self.assertEqual(result['arm_mopa'],dict(lower=78,upper=78))
    def test_branch_dependent_extent_remains_bounded(self):
        flag=V('flag','bool');i=V('i','i64');size=V('size','i64')
        one,c1=constant(1,'one');five,c5=constant(5,'five')
        choose=I('if_values',args=(flag,one,five),attrs={'then_count':1,'results':(size,)},body=[c1,c5])
        body=[loop(7,[choose,loop(size,[loop(i,[I('arm_mopa')],name='j')],name='k')])]
        result=count_operations(body)['operations']['arm_mopa']
        self.assertLessEqual(result['lower'],21)
        self.assertGreaterEqual(result['upper'],105)
        self.assertNotEqual(result['lower'],result['upper'])
    def test_classifier_ignores_uncertain_nonmatrix_counts(self):
        flag=V('flag','bool');i=V('i','i64')
        body=[loop(10**9,[loop(i,[I('if',args=(flag,),body=[I('arm_fexpa')]),I('arm_mopa')],name='j')])]
        result=count_operations(body,count_key=lambda ins:'matrix' if ins.op=='arm_mopa' else None)
        n=10**9*(10**9-1)//2
        self.assertEqual(result['operations'],{'matrix':dict(lower=n,upper=n)})
        self.assertLess(result['visited_nodes'],100)
    def test_unknown_control_does_not_gain_an_exact_count(self):
        flag=V('flag','bool');i=V('i','i64')
        body=[loop(7,[loop(i,[I('if',args=(flag,),body=[I('while')]),I('arm_mopa')],name='j')])]
        self.assertIsNone(count_operations(body)['operations'])

if __name__=='__main__':unittest.main()
