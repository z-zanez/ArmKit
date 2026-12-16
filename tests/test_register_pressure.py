import unittest

from aks.lowering import Instruction, Value
from aks.register_pressure import acyclic_simd_liveness, structured_simd_liveness


class RegisterPressureTests(unittest.TestCase):
    def test_scalar_and_vector_share_simd_storage(self):
        x, y, total, pg = Value('x', 'vf32'), Value('y', 'vf32'), Value('total', 'f32'), Value('pg', 'vpred')
        body = [Instruction('load', x), Instruction('load', y), Instruction('predicate', pg),
                Instruction('constant', total), Instruction('store', args=(pg, x, y, total))]
        report = acyclic_simd_liveness(body)
        self.assertEqual(report['simd_values'], 3)
        self.assertEqual(report['predicate_values'], 1)
        self.assertEqual(report['live_in'], ())
        self.assertFalse(report['physical_register_count'])

    def test_branch_outputs_are_not_live_before_their_definitions(self):
        x, y, z = (Value(name, 'vf32') for name in ('x', 'y', 'z'))
        flag = Value('flag', 'bool')
        body = [Instruction('load', x), Instruction('if_value', z, (flag, y, x),
                body=[Instruction('negate', y, (x,))]), Instruction('store', args=(z,))]
        report = acyclic_simd_liveness(body)
        self.assertEqual(report['vector_values'], 1)
        self.assertEqual(report['live_in'], ())

    def test_exclusive_branch_temporaries_do_not_overlap(self):
        x, a, b, c, d, z = (Value(name, 'vf32') for name in ('x', 'a', 'b', 'c', 'd', 'z'))
        flag = Value('flag', 'bool')
        body = [Instruction('load', x), Instruction('if_values', args=(flag, b, d),
                attrs={'results': (z,), 'then_count': 2},
                body=[Instruction('negate', a, (x,)), Instruction('add', b, (x, a)),
                      Instruction('negate', c, (x,)), Instruction('add', d, (x, c))]),
                Instruction('store', args=(z,))]
        report = acyclic_simd_liveness(body)
        self.assertEqual(report['vector_values'], 2)
        self.assertEqual(report['live_in'], ())

    def test_live_ins_and_unknown_regions(self):
        x = Value('x', 'vf32')
        self.assertEqual(acyclic_simd_liveness([Instruction('store', args=(x,))])['live_in'], (x,))
        self.assertIsNone(acyclic_simd_liveness([Instruction('for')]))
        self.assertIsNone(acyclic_simd_liveness([Instruction('if_values')]))

    def test_half_predicates_are_not_vector_registers(self):
        pg, x = Value('ph', 'vpred16'), Value('half', 'f16')
        report = structured_simd_liveness([Instruction('use', args=(pg,x))])
        self.assertEqual(report['simd_values'], 1)
        self.assertEqual(report['predicate_values'], 1)

    def test_invariant_survives_past_last_local_use_to_next_iteration(self):
        capture, a, b, c = (Value(n,'vf32') for n in ('capture','a','b','c'))
        iv = Value('iv','i64')
        body = [Instruction('store',args=(capture,)),Instruction('load',a),
                Instruction('load',b),Instruction('add',c,(a,b)),Instruction('store',args=(c,))]
        self.assertEqual(acyclic_simd_liveness(body)['simd_values'],2)
        report=structured_simd_liveness([Instruction('for',attrs={'iv':iv,'extent':1000000},body=body)])
        self.assertEqual(report['simd_values'],3)
        self.assertEqual(report['live_in'],(capture,))
        once=structured_simd_liveness([Instruction('for',attrs={'iv':iv,'extent':1},body=body)])
        self.assertEqual(once['simd_values'],2)

    def test_carried_results_and_initials_bind_at_loop_boundary(self):
        init, acc, update, result, invariant = (Value(n,'vf32') for n in ('init','acc','update','result','invariant'))
        loop=Instruction('reduce_group',args=(update,),attrs={'iv':Value('i','i64'),'extent':9,
            'accs':(acc,),'results':(result,),'initials':(init,)},
            body=[Instruction('add',update,(acc,invariant))])
        report=structured_simd_liveness([loop],live_out=(result,))
        self.assertEqual(report['live_in'],(init,invariant))
        self.assertEqual(report['simd_values'],2)
        empty=Instruction('reduce_group',args=loop.args,attrs={**loop.attrs,'extent':0},body=loop.body)
        self.assertEqual(structured_simd_liveness([empty],live_out=(result,))['live_in'],(init,))

    def test_loop_branch_alternatives_and_za_do_not_sum_storage(self):
        x,a,b,c,d,z=(Value(n,'vf32') for n in ('x','a','b','c','d','z'))
        branch=Instruction('if_values',args=(Value('flag','bool'),b,d),
            attrs={'results':(z,),'then_count':2},body=[Instruction('negate',a,(x,)),
                Instruction('add',b,(x,a)),Instruction('negate',c,(x,)),Instruction('add',d,(x,c))])
        body=[branch,Instruction('arm_mopa',args=(z,x),attrs={'tile':3})]
        report=structured_simd_liveness([Instruction('for',attrs={'extent':12},body=body)])
        self.assertEqual(report['simd_values'],2)
        self.assertEqual(report['live_in'],(x,))
        self.assertFalse(report['physical_register_count'])

    def test_unknown_control_and_malformed_carried_state_fail_closed(self):
        for ins in (Instruction('while'),Instruction('arm_stream'),Instruction('for'),
                    Instruction('reduce_group',attrs={'extent':3,'accs':(Value('x','vf32'),)})):
            self.assertIsNone(structured_simd_liveness([ins]))


class RegisterAnalysisReuseTests(unittest.TestCase):
    @staticmethod
    def nested(depth):
        capture, a, b, c = (Value(n, 'vf32') for n in ('capture', 'a', 'b', 'c'))
        body = [Instruction('store', args=(capture,)), Instruction('load', a),
                Instruction('load', b), Instruction('add', c, (a,b)),
                Instruction('store', args=(c,))]
        for index in range(depth):
            body = [Instruction('for', attrs={'iv': Value('i'+str(index),'i64'),
                                              'extent':1000000}, body=body)]
        return body

    def test_nested_backedges_reuse_identical_live_out_summaries(self):
        from unittest.mock import patch
        import aks.register_pressure as pressure
        with patch.object(pressure, 'iter_values', wraps=pressure.iter_values) as visits:
            report = pressure.structured_simd_liveness(self.nested(18))
        self.assertIsNotNone(report)
        self.assertEqual(report['simd_values'], 3)
        self.assertEqual(report['live_in'], (Value('capture','vf32'),))
        self.assertLess(visits.call_count, 1500)

    def test_summary_lifetime_does_not_cross_ir_rewrites(self):
        body = self.nested(4)
        self.assertEqual(structured_simd_liveness(body)['simd_values'], 3)
        inner = body[0].body[0].body[0].body[0].body
        first,second=Value('other','vf32'),Value('extra','vf32')
        inner.append(Instruction('use',args=(first,second)))
        updated = structured_simd_liveness(body)
        self.assertEqual(updated['simd_values'], 5)
        self.assertEqual(set(updated['live_in']), {Value('capture','vf32'), first, second})

    def test_analysis_budget_fails_closed(self):
        self.assertIsNone(structured_simd_liveness(self.nested(66)))
        self.assertIsNone(acyclic_simd_liveness([Instruction('use') for _ in range(20001)]))

    def test_branch_slices_keep_distinct_summaries(self):
        x=Value('x','vf32');flag=Value('flag','bool')
        result=Value('out','vf32')
        then=[Instruction('load', Value('a'+str(i),'vf32')) for i in range(7)]
        else_=[Instruction('load', Value('b'+str(i),'vf32')) for i in range(3)]
        then_value,else_value=Value('left','vf32'),Value('right','vf32')
        then.append(Instruction('combine',then_value,tuple(i.result for i in then)))
        else_.append(Instruction('combine',else_value,tuple(i.result for i in else_)))
        branch=Instruction('if_values',args=(flag,then_value,else_value),
            attrs={'results':(result,), 'then_count':len(then)},body=then+else_)
        body=[Instruction('for',attrs={'extent':3},body=[branch,Instruction('use',args=(result,x))])]
        report=structured_simd_liveness(body)
        self.assertEqual(report['simd_values'],8)
        self.assertEqual(report['live_in'],(x,))


    def test_reuse_continues_after_distinct_regions_fill_the_memo(self):
        capture = Value('capture','vf32')
        later = [Instruction('for', attrs={'extent':2},
                             body=[Instruction('use',args=(capture,))]) for _ in range(300)]
        report = structured_simd_liveness([*self.nested(18), *later])
        self.assertIsNotNone(report)
        self.assertEqual(report['simd_values'],3)
        self.assertEqual(report['live_in'],(capture,))
