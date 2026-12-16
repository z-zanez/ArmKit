import unittest
from fractions import Fraction
from aks.lowered_work import count_operations
from aks.lowering import Instruction as I,Value as V
from test_lowered_work import constant,loop
from aks.work_sums import _sum_variable,_scalar_constant
class IntegerCoefficientTests(unittest.TestCase):
    def test_divisible_affine_coefficient_beyond_float_integer_precision(self):
        coefficient=2**53+1
        i=V('i','i64');product=V('product','i64');extent=V('extent','i64')
        multiplier,cm=constant(3*coefficient,'multiplier')
        divisor,cd=constant(3,'divisor')
        block=[loop(3,[cm,cd,I('mul',product,(i,multiplier)),
                    I('idiv',extent,(product,divisor)),
                    loop(extent,[I('arm_mopa')],name='j')])]
        expected=3*coefficient
        self.assertEqual(count_operations(block)['operations']['arm_mopa'],
                         dict(lower=expected,upper=expected))
    def test_nonintegral_power_sum_coefficients_remain_exact(self):
        n=10**9
        result=_sum_variable({((0,2),):1},0,{():n})
        self.assertEqual(_scalar_constant(result),n*(n-1)*(2*n-1)//6)
        result=_sum_variable({((0,1),):Fraction(1,2)},0,{():3})
        self.assertEqual(_scalar_constant(result),Fraction(3,2))
