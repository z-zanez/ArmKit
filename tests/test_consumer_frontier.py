"""A shared typed frontier must account for every use and effect boundary."""
import unittest

from aks import Kernel,input_tensor
from aks.assertions import after
from aks.consumer_frontier import column_frontier
from aks.region_operands import operand_consumers


def inspect(producer,reductions,outputs,**options):
    graph=Kernel('frontier',outputs)
    return column_frontier(producer,reductions,users=operand_consumers(graph.nodes),
        outputs=set(graph.outputs),once=options.pop('once',()),
        completed=options.pop('completed',lambda _:False),**options)


class ConsumerFrontierTests(unittest.TestCase):
    def test_both_orientations_and_multiple_matrix_consumers(self):
        p=input_tensor('p',(33,17)).exp()
        reductions=(p.sum(0),p.max(0))
        left=p.T@input_tensor('a',(33,19))
        right=input_tensor('b',(11,33))@p
        frontier=inspect(p,reductions,(*reductions,left,right))
        self.assertIs(frontier.producer,p)
        self.assertEqual(frontier.reductions,reductions)
        self.assertEqual({(u.product,u.axis) for u in frontier.matrix_uses},{(left,0),(right,1)})
        self.assertEqual(frontier.conversions,frozenset())
        self.assertEqual(frontier.completed_effects,frozenset())

    def test_fp32_reduction_and_distinct_rounding_boundaries(self):
        p=input_tensor('p',(33,17)).exp(); total=p.sum(0)
        rounded=[p.cast(t) for t in ('bf16','f16')]
        products=[x.T@input_tensor('weight'+str(i),(33,19),x.dtype) for i,x in enumerate(rounded)]
        frontier=inspect(p,(total,),(total,*products),operand_dtypes=('bf16','f16'),allow_conversion=True)
        self.assertEqual(frontier.conversions,frozenset(rounded))
        self.assertEqual({u.operand.dtype.value for u in frontier.matrix_uses},{'bf16','f16'})
        self.assertIsNone(inspect(p,(total,),(total,*products)))
        wrong_total=rounded[0].sum(0)
        self.assertIsNone(inspect(p,(wrong_total,),(wrong_total,products[0]),
            operand_dtypes=('bf16',),allow_conversion=True))

    def test_effect_completion_is_retained_not_assumed(self):
        p=input_tensor('p',(33,17)).exp(); token=input_tensor('effect',(),'i32')
        ordered=after(token,p)
        total=ordered.sum(0)
        product=ordered.T@input_tensor('w',(33,19))
        self.assertIsNone(inspect(p,(total,),(total,product)))
        frontier=inspect(p,(total,),(total,product),completed=lambda value:value is token)
        self.assertEqual(frontier.completed_effects,frozenset((token,)))

    def test_public_views_extra_users_and_wrong_axis_close_no_frontier(self):
        p=input_tensor('p',(33,17)).exp(); total=p.sum(0)
        product=p.T@input_tensor('w',(33,19))
        for escape in (p,p.T,p+1,p.sum(1)):
            self.assertIsNone(inspect(p,(total,),(total,product,escape)))
        wrong=p@input_tensor('wrong',(17,19))
        self.assertIsNone(inspect(p,(total,),(total,wrong)))
        wrong_reduction=p.sum(1)
        self.assertIsNone(inspect(p,(wrong_reduction,),(wrong_reduction,product)))
        self.assertIsNone(inspect(p,(),(product,)))

    def test_prepared_once_and_second_conversion_are_boundaries(self):
        p=input_tensor('p',(33,17)).exp(); total=p.sum(0)
        operand=p.T; product=operand@input_tensor('w',(33,19))
        for options in (dict(once={operand}),dict(prepared={operand})):
            self.assertIsNone(inspect(p,(total,),(total,product),**options))
        converted=p.cast('bf16').cast('f32')
        product=converted.T@input_tensor('w',(33,19))
        self.assertIsNone(inspect(p,(total,),(total,product),
            operand_dtypes=('f32','bf16'),allow_conversion=True))

    def test_double_transpose_keeps_operand_axis(self):
        p=input_tensor('p',(33,17)).exp(); total=p.min(0)
        operand=p.T.T
        product=input_tensor('w',(19,33))@operand
        frontier=inspect(p,(total,),(total,product))
        self.assertEqual(len(frontier.matrix_uses),1)
        self.assertIs(frontier.matrix_uses[0].operand,operand)
        self.assertEqual(frontier.matrix_uses[0].axis,1)

    def test_prepared_intermediate_view_is_not_recomputed(self):
        p=input_tensor('p',(33,17)).exp(); total=p.sum(0)
        view=p.T
        token=input_tensor('effect',(),'i32')
        operand=after(token,view)
        product=operand@input_tensor('w',(33,19))
        self.assertIsNotNone(inspect(p,(total,),(total,product),completed=lambda _:True))
        self.assertIsNone(inspect(p,(total,),(total,product),completed=lambda _:True,prepared={view}))


if __name__=='__main__':unittest.main()
