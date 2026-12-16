import unittest
from aks.tuning_rounds import balanced_order,paired_order,paired_rounds,report_order


class TuningOrderTests(unittest.TestCase):
    def test_every_even_prefix_balances_each_pair(self):
        for count in (1,2,3,5,9,15,32):
            orders=[balanced_order(count,r) for r in range(25)]
            for o in orders:self.assertEqual(sorted(o),list(range(count)))
            for size in range(2,26):
                for a in range(count):
                    for b in range(a+1,count):
                        before=sum(o.index(a)<o.index(b) for o in orders[:size])
                        self.assertLessEqual(abs(2*before-size),size%2)

    def test_linear_drift_balances_adjacent_pair_means(self):
        tick=[0]
        def measure(i):
            tick[0]+=1
            return 100+i+tick[0]
        samples,_=paired_rounds(range(9),24,measure=measure,expired=lambda:False,check_context=lambda:None)
        for start in range(0,24,2):
            self.assertEqual(len({sum(values[start:start+2])/2-i
                                  for i,values in samples.items()}),1)

    def test_budget_ends_only_between_complete_rounds(self):
        calls=[]
        samples,orders=paired_rounds((3,7,11),20,
            measure=lambda i:calls.append(i) or i,
            expired=lambda:len(calls)>=9,check_context=lambda:None)
        self.assertEqual(len(orders),3)
        self.assertTrue(all(len(v)==3 for v in samples.values()))
        self.assertEqual(orders[1],orders[0][::-1])

    def test_legacy_reports_keep_the_original_order(self):
        for count in (2,3,9):
            for index in range(24):
                self.assertEqual(report_order({},count,index),paired_order(count,index))
                self.assertEqual(report_order({'order_scheme':'adjacent-reverse-v1'},count,index),balanced_order(count,index))
        with self.assertRaises(ValueError):report_order({'order_scheme':'unknown'},3,0)


if __name__=='__main__':unittest.main()
