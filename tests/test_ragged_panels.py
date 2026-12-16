from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from aks import Tile, TensorType
from aks.logical_candidates import generate
from aks.logical_complete_domain import refine_ragged


class RaggedPanelTests(unittest.TestCase):
    def setUp(self):
        self.specs = dict(r=Tile('x', 0), k=Tile('x', 1, 'reduction'))
        self.tensors = dict(x=TensorType((208, 241)))
        self.resources = NS(workers=32, cache_bytes=768 << 10, target=NS(sme_bits=512))
        self.entry = NS(function=NS(backend='llvm', resources=self.resources))
        self.anchor = dict(tiles=dict(r=32, k=256))
        self.grid = [7, 61]
        self.base = dict(physical_grid=self.grid, logical_grid=self.grid, preparation=None,
                         source_matrix_expressions=2)
        self.b = NS(unknown=(), stages=[dict(waves=14)], demands={
            'compute:matrix_bf16': (80, 100), 'compute:memory_issue': (50, 90),
            'compute:vector_alu': (60, 100)})
        self.a = NS(unknown=(), stages=[dict(waves=4)], demands={
            'compute:matrix_bf16': (80, 100), 'compute:memory_issue': (40, 80),
            'compute:vector_alu': (60, 90)})
        self.plan = dict(preparation=None, physical_grid=[2,61], logical_grid=[2,61],
                         active_worker_workspace_bytes=64 << 10)

    def select(self, axes=('r','k')):
        options = generate(self.specs,self.tensors,{},self.resources)
        with patch('aks.logical_complete_domain._inspect_option',return_value=self.plan), \
             patch('aks.logical_complete_domain.extract',return_value=self.a):
            return refine_ragged(self.entry,None,self.specs,axes,options,self.anchor,self.tensors,
                                 self.base,self.b,{},[])

    def test_joint_tile_requires_reduced_work_and_cache_fit(self):
        self.assertEqual(self.select()['tiles'],dict(r=112,k=128))
        self.assertIsNone(self.select(('k',)))
        with patch.dict(self.base,logical_grid=[8,61]):
            self.assertIsNone(self.select())
        with patch.dict(self.plan,physical_grid=[2,62],logical_grid=[2,62]):
            self.assertIsNone(self.select())
        with patch.dict(self.a.demands,{'compute:vector_alu': (30,100)}):
            self.assertIsNone(self.select())
        with patch.dict(self.plan,active_worker_workspace_bytes=self.resources.cache_bytes):
            self.assertIsNone(self.select())

    def test_combining_panels_requires_independent_memory_and_export_bounds(self):
        from aks.logical_complete_domain import _combine_reduction_tiles
        full = dict(r=112, k=241)
        work = NS(unknown=(), stages=[{}], demands=dict(self.a.demands))
        self.a.demands['compute:za_read'] = (10, 20)
        work.demands.update({'compute:matrix_bf16': (70, 90),
                             'compute:vector_alu': (50, 80),
                             'compute:memory_issue': (40, 75),
                             'compute:za_read': (10, 20)})
        def choose():
            return _combine_reduction_tiles(self.entry, None, self.specs, self.tensors,
                                            full, self.plan, self.a, {}, [])
        resident = dict(working_set_bytes=65536, input_residency_bytes=32768)
        with patch('aks.logical_complete_domain.rank', return_value=[resident]), \
             patch('aks.logical_complete_domain._inspect_option', return_value=self.plan), \
             patch('aks.logical_complete_domain.extract', return_value=work):
            self.assertEqual(choose()['tiles'], full)
            with patch.dict(work.demands, {'compute:za_read': (11, 21)}):
                self.assertIsNone(choose())
            with patch.dict(work.demands, {'compute:memory_issue': (50, 81)}):
                self.assertIsNone(choose())

    def test_grouped_plan_keeps_its_physical_grid(self):
        self.base.update(physical_grid=[4,61])
        self.plan.update(physical_grid=[4,61],logical_grid=[7,61])
        self.assertEqual(self.select()['tiles'],dict(r=32,k=241))
        self.plan.update(physical_grid=[7,61])
        self.assertIsNone(self.select())

    def test_exact_key_panel_must_compensate_for_joint_exports(self):
        from aks.logical_complete_domain import _exact_ragged
        tiles = dict(r=32, k=241)
        options = generate(self.specs, self.tensors, {}, self.resources)
        plan = dict(self.plan, physical_grid=self.grid, logical_grid=self.grid)
        self.a.demands['compute:za_read'] = (20, 20)
        exact = NS(unknown=(), stages=[{}], demands=dict(self.a.demands))
        exact.demands.update({'compute:za_read': (10, 15), 'compute:vector_alu': (50, 82),
                              'compute:memory_issue': (40, 85)})
        def choose():
            return _exact_ragged(self.entry, None, options, tiles, {}, [], self.base, self.a)
        with patch('aks.logical_complete_domain._inspect_option', return_value=plan), \
             patch('aks.logical_complete_domain.extract', return_value=exact):
            self.assertEqual(choose()['tiles'], tiles)
            with patch.dict(exact.demands, {'compute:memory_issue': (50, 95)}):
                self.assertIsNone(choose())
            with patch.dict(exact.demands, {'compute:za_read': (20, 20)}):
                self.assertIsNone(choose())
            with patch.dict(plan, physical_grid=[4, 61]):
                self.assertIsNone(choose())

    def test_candidate_budget_and_explicit_tiles(self):
        def candidates(tensors, fixed):
            return generate(self.specs,tensors,fixed,self.resources)
        self.assertFalse(any(r['origin']=='joint-tail-panels' for r in
                             candidates(dict(x=TensorType((2048,4095))),{})))
        self.assertTrue(all(r['tiles']['k']==55 for r in candidates(self.tensors,dict(k=55))))
