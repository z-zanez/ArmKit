"""Physical preparation reuse must justify an automatic cache-driven row split."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from aks.logical_tile_selection import _compact_resident

class ResidentRows(unittest.TestCase):
    def select(self, *, prep=None, scratch=360, capacity=1024, rows=96, backend='llvm'):
        fn=NS(backend=backend,resources=NS(cache_bytes=capacity,workers=4))
        entry=NS(function=fn)
        specs=dict(q=NS(kind='parallel',tensor='x',axis=0),k=NS(kind='reduction',tensor='x',axis=1))
        anchor=dict(tiles=dict(q=rows,k=128))
        option=dict(tiles=dict(q=32,k=128),cache_mode='resident-domain',input_residency_bytes=180)
        traces={1:(object(),(3,8),object())}
        plan=dict(source_matrix_expressions=2,active_worker_workspace_bytes=scratch,compute_tasks=8)
        physical=dict(preparation=prep,active_worker_workspace_bytes=160,compute_tasks=24)
        with patch('aks.logical_tile_plans.inspect_resources',return_value=physical) as inspect:
            result=_compact_resident(entry,None,specs,('q','k'),[anchor,option],anchor,
                dict(x=NS(shape=(96,128))),plan,NS(demands={'compute:matrix_bf16':1}),traces,[])
        return (result['tiles'] if result else None),inspect.call_count
    def test_owner_reuse_and_reduced_scratch(self):
        self.assertEqual(self.select(prep=dict(domain_axes=[1],avoided_packed_bytes=100)),(dict(q=32,k=128),1))
    def test_plain_split_or_unnecessary_pressure_preserves_anchor(self):
        self.assertEqual(self.select(),(None,1))
        self.assertEqual(self.select(prep=dict(domain_axes=[1],avoided_packed_bytes=0)),(None,1))
        self.assertEqual(self.select(scratch=120),(None,0))
        self.assertEqual(self.select(backend='c'),(None,0))

    def test_unpadded_domain_respects_occupancy_cache_and_explicit_reduction(self):
        specs = dict(q=NS(kind='parallel', tensor='x', axis=0),
                     k=NS(kind='reduction', tensor='x', axis=1))
        fn = NS(backend='llvm', resources=NS(cache_bytes=1024, workers=4,
                                              target=NS(sme_bits=512)))
        anchor = dict(tiles=dict(q=32, k=64))
        compact = dict(tiles=dict(q=32, k=48), origin='equal-trip-compact',
                       input_residency_bytes=128)
        whole = dict(tiles=dict(q=48, k=48), origin='resident-unpadded-domain',
                     input_residency_bytes=128)
        plan = dict(source_matrix_expressions=2, active_worker_workspace_bytes=256)
        def select(tasks, workspace, axes=('q', 'k')):
            physical = dict(compute_tasks=tasks, active_worker_workspace_bytes=workspace)
            small = dict(compute_tasks=8, active_worker_workspace_bytes=192)
            with patch('aks.logical_tile_plans.inspect_resources', side_effect=[physical, small]):
                result = _compact_resident(NS(function=fn), None, specs, axes,
                    [anchor, compact, whole], anchor, dict(x=NS(shape=(48, 48))),
                    plan, NS(demands={'compute:matrix_bf16': 1}),
                    {1: (None, (8,), None), 2: (None, (4,), None)}, [])
            return result and result['tiles']
        self.assertEqual(select(4, 320), whole['tiles'])
        self.assertEqual(select(2, 320), compact['tiles'])
        self.assertEqual(select(4, 448), compact['tiles'])
        self.assertIsNone(select(4, 320, ('q',)))

    def test_priced_unpadding_requires_less_work_and_the_same_dispatch(self):
        from copy import deepcopy
        from aks.logical_tile_selection import _prefer_unpadded
        before = dict(q=32, k=64)
        after = dict(q=32, k=48)
        base = dict(status='inspected', tiles=before, cost=dict(predicted_ns=100),
                    features=dict(stages=[dict(role='compute', owner_tasks=8, waves=2,
                                               invocations=16)],
                                  demands={'compute:matrix_bf16': [24, 24]},
                                  storage=dict(cache_windows=[{}], prepared_packed_bytes=128,
                                               private_reservation_bytes=256)))
        row = deepcopy(base)
        row.update(tiles=after, cost=dict(predicted_ns=90))
        row['features']['demands']['compute:matrix_bf16'] = [18, 18]
        row['features']['storage']['prepared_packed_bytes'] = 96
        self.assertTrue(_prefer_unpadded(before, after, [base, row]))
        row['features']['stages'][0]['waves'] += 1
        self.assertFalse(_prefer_unpadded(before, after, [base, row]))
        row['features']['stages'][0]['waves'] -= 1
        row['features']['demands']['compute:matrix_bf16'][1] = None
        self.assertFalse(_prefer_unpadded(before, after, [base, row]))
