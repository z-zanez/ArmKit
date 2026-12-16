"""Extra geometry preserves the qualified preceding choice and its budgets."""
from fractions import Fraction
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from aks.logical_half_selection import select


class FullReductionSelectionTests(unittest.TestCase):
    def row(self, key):
        return (Fraction(key), (key,), dict(rows=key), key, (8,), None)

    def plan(self, work, workspace=64, lower=None, matrix=10):
        return dict(compute_tasks=8,workers=4,active_worker_workspace_bytes=workspace,
            lowered_work=dict(operations={
                'arm_mopa_bf16':dict(lower=matrix,upper=matrix),
                'arm_vector_load':dict(lower=work if lower is None else lower,upper=work)}))

    def test_extras_must_improve_preceding_winner(self):
        fn=SimpleNamespace(resources=SimpleNamespace(cache_bytes=256))
        preceding,anchor,extra=self.row(1),self.row(2),self.row(3)
        plans={1:self.plan(100),2:self.plan(300,128),3:self.plan(200)}
        with patch('aks.logical_tile_plans._inspect_execution',side_effect=lambda f,a,g,**kw:plans[a]):
            self.assertEqual(select(fn,[preceding],anchor,alternatives=[extra]),(dict(rows=1),True))
        plans[3]=self.plan(80)
        with patch('aks.logical_tile_plans._inspect_execution',side_effect=lambda f,a,g,**kw:plans[a]):
            self.assertEqual(select(fn,[preceding],anchor,alternatives=[extra]),(dict(rows=3),True))

    def test_bounds_storage_and_matrix_guards(self):
        fn=SimpleNamespace(resources=SimpleNamespace(cache_bytes=256))
        preceding,anchor,extra=self.row(1),self.row(2),self.row(3)
        for candidate in (self.plan(90,lower=80),self.plan(50,workspace=129),self.plan(50,matrix=11)):
            plans={1:self.plan(100,lower=80),2:self.plan(300,128),3:candidate}
            with patch('aks.logical_tile_plans._inspect_execution',side_effect=lambda f,a,g,**kw:plans[a]):
                self.assertEqual(select(fn,[preceding],anchor,alternatives=[extra]),(dict(rows=1),True))

    def test_more_storage_can_trade_for_less_work_inside_anchor_budget(self):
        fn=SimpleNamespace(resources=SimpleNamespace(cache_bytes=256))
        preceding,anchor,extra=self.row(1),self.row(2),self.row(3)
        for storage,expected in ((64,3),(80,3),(128,3),(129,1)):
            plans={1:self.plan(100),2:self.plan(300,128),3:self.plan(80,storage)}
            with self.subTest(storage=storage), patch('aks.logical_tile_plans._inspect_execution',
                    side_effect=lambda f,a,g,**kw:plans[a]):
                self.assertEqual(select(fn,[preceding],anchor,alternatives=[extra]),(dict(rows=expected),True))

    def test_cache_budget_remains_independent_of_anchor_allocation(self):
        fn=SimpleNamespace(resources=SimpleNamespace(cache_bytes=256))
        preceding,anchor,extra=self.row(1),self.row(2),self.row(3)
        for storage,expected in ((191,3),(192,3),(193,1)):
            plans={1:self.plan(100),2:self.plan(300,256),3:self.plan(80,storage)}
            with self.subTest(storage=storage), patch('aks.logical_tile_plans._inspect_execution',
                    side_effect=lambda f,a,g,**kw:plans[a]):
                self.assertEqual(select(fn,[preceding],anchor,alternatives=[extra]),(dict(rows=expected),True))

    def test_equal_work_prefers_smaller_storage(self):
        fn=SimpleNamespace(resources=SimpleNamespace(cache_bytes=256))
        plans={1:self.plan(100),2:self.plan(300,128),3:self.plan(100,80)}
        with patch('aks.logical_tile_plans._inspect_execution',side_effect=lambda f,a,g,**kw:plans[a]):
            self.assertEqual(select(fn,[self.row(1)],self.row(2),alternatives=[self.row(3)]),
                             (dict(rows=1),True))

    def test_alternative_budget_is_bounded_and_duplicates_are_not_revisited(self):
        fn=SimpleNamespace(resources=SimpleNamespace(cache_bytes=256))
        calls=[]
        def inspect(f,a,g,**kw):
            calls.append(a)
            return self.plan(100 if a==1 else 300 if a==2 else 40+a,128 if a==2 else 64)
        with patch('aks.logical_tile_plans._inspect_execution',side_effect=inspect):
            selected,complete=select(fn,[self.row(1)],self.row(2),
                                    alternatives=[self.row(i) for i in (1,3,4,5,6,7)])
        self.assertTrue(complete)
        self.assertEqual(selected,dict(rows=3))
        self.assertEqual(calls,[1,2,3,4,5])

    def test_failed_extra_preserves_selection_without_caching_failure(self):
        fn=SimpleNamespace(resources=SimpleNamespace(cache_bytes=256))
        def inspect(f,a,g,**kw):
            if a==3:raise ValueError('unsupported')
            return self.plan(100 if a==1 else 300)
        with patch('aks.logical_tile_plans._inspect_execution',side_effect=inspect):
            self.assertEqual(select(fn,[self.row(1)],self.row(2),alternatives=[self.row(3)]),
                             (dict(rows=1),False))

if __name__=='__main__':unittest.main()
