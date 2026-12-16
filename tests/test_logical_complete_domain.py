import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from aks.logical_complete_domain import refine


class CompleteDomainTests(unittest.TestCase):
    def setUp(self):
        self.entry = NS(function=NS(backend='llvm', resources=NS(
            target=NS(sme_bits=512), workers=4, cache_bytes=8000)))
        self.specs = dict(r=NS(kind='parallel', tensor='x', axis=0),
                          k=NS(kind='reduction', tensor='x', axis=1))
        self.tensors = dict(x=NS(shape=(64, 96)))
        self.anchor = dict(tiles=dict(r=64, k=32))
        self.whole = dict(tiles=dict(r=64, k=96), working_set_bytes=7000,
                          input_residency_bytes=1000, compute_tasks=4)
        self.base = dict(preparation=None, source_matrix_expressions=2, physical_grid=[1,4])
        self.other = dict(physical_grid=[1,4], preparation=None, active_worker_workspace_bytes=6000)
        self.before = NS(demands={'compute:matrix_bf16':[64,64], 'compute:scalar_control':[80,95]})
        self.after = NS(demands={'compute:matrix_bf16':[64,64], 'compute:scalar_control':[50,70]})

    def select(self, axes=('r','k')):
        with patch('aks.logical_complete_domain._inspect_execution', return_value=self.other), \
             patch('aks.logical_complete_domain.extract', return_value=self.after):
            return refine(self.entry, None, self.specs, axes, [self.anchor,self.whole],
                          self.anchor,self.tensors,self.base,self.before,{1:(None,(1,4),None)},[])

    def test_equal_matrix_work_requires_disjoint_control_bounds(self):
        self.assertEqual(self.select()['tiles'],self.whole['tiles'])
        self.after.demands['compute:scalar_control']=[60,85]
        self.assertIsNone(self.select())
        self.after.demands['compute:matrix_bf16']=[52,60]
        self.assertIsNotNone(self.select())

    def test_preserve_grid_preparation_and_cache_budget(self):
        for changes in (dict(physical_grid=[2,4]),dict(preparation={'axes':[1]}),
                        dict(active_worker_workspace_bytes=7400)):
            with self.subTest(changes=changes), patch.dict(self.other, changes):
                self.assertIsNone(self.select())
        self.assertIsNone(self.select(('r',)))
        self.after.demands['compute:matrix_bf16']=[48,None]
        self.assertIsNone(self.select())

    def test_partial_groups_need_saturated_workers_and_a_smaller_matrix_bound(self):
        self.entry.function.resources.cache_bytes = 65536
        self.base.update(physical_grid=[3, 4], logical_grid=[11, 4])
        self.anchor['tiles'] = dict(r=16, k=96)
        stage = dict(role='compute', storage_access=dict(unresolved_accesses=0,
                     regions=[dict(kind='arm_stream', contains_matrix=True, accessed_bytes=32000)]))
        self.other['lowered_work'] = dict(stages=[stage])
        self.after.demands['compute:matrix_bf16'] = [48, 48]
        self.assertEqual(self.select()['reason'], 'grouped-tail-work')
        with patch.dict(self.base, logical_grid=[6, 4], physical_grid=[3, 4]), \
             patch.dict(self.anchor, tiles=dict(r=12, k=96)):
            self.assertEqual(self.select()['reason'], 'grouped-tail-work')
        for changes in (dict(unresolved_accesses=1), dict(prepared_scope='owner'),
                        dict(regions=[]), dict(regions=[dict(kind='arm_stream',
                             contains_matrix=True, accessed_bytes=65000)])):
            with self.subTest(changes=changes), patch.dict(stage['storage_access'], changes):
                self.assertIsNone(self.select())
        self.after.demands['compute:matrix_bf16'] = [60, 64]
        self.assertIsNone(self.select())
        self.after.demands['compute:matrix_bf16'] = [48, 48]
        self.entry.function.resources.workers = 5
        self.whole['compute_tasks'] = 64
        self.assertIsNone(self.select())

    def test_wave_screen_accounts_for_underfilled_last_wave(self):
        from aks.logical_complete_domain import _may_reduce_wave_rows
        # Five groups of width two cover ten logical programs.
        self.assertTrue(_may_reduce_wave_rows(304, 32, [10, 320], [5, 320], 32))
        self.assertFalse(_may_reduce_wave_rows(304, 32, [10, 33], [5, 33], 32))
        self.assertTrue(_may_reduce_wave_rows(304, 32, [12, 33], [5, 33], 32))

    def test_unpadded_incumbent_is_costed_only_if_the_whole_panel_fits(self):
        self.entry.function.resources.cache_bytes = 65536
        self.anchor['tiles'] = dict(r=16, k=96)
        self.base.update(physical_grid=[3, 4], logical_grid=[11, 4])
        access = dict(unresolved_accesses=0, regions=[
            dict(kind='arm_stream', contains_matrix=True, accessed_bytes=32000)])
        self.other['lowered_work'] = dict(stages=[dict(role='compute', storage_access=access)])
        self.after.demands['compute:matrix_bf16'] = [48, 48]
        def choose():
            return refine(self.entry, None, self.specs, ('r', 'k'), [self.anchor, self.whole],
                          self.anchor, self.tensors, self.base, None, {}, [])
        with patch('aks.logical_complete_domain._inspect_option',
                   side_effect=[self.other, self.base]) as inspect, patch(
                   'aks.logical_complete_domain.extract',
                   side_effect=lambda plan: self.after if plan is self.other else self.before):
            self.assertEqual(choose()['tiles'], self.whole['tiles'])
            self.assertEqual([call.args[3] for call in inspect.call_args_list],
                             [self.whole['tiles'], self.anchor['tiles']])
        access['regions'][0]['accessed_bytes'] = 65536
        with patch('aks.logical_complete_domain._inspect_option', return_value=self.other) as inspect:
            self.assertIsNone(choose())
            self.assertEqual(inspect.call_count, 1)
        self.whole['working_set_bytes'] = 65537
        with patch('aks.logical_complete_domain._inspect_option') as inspect:
            self.assertIsNone(choose())
            inspect.assert_not_called()

    def test_bounded_portfolio_exposes_intermediate_panel_and_honors_fixed_axes(self):
        from aks import Tile, TensorType
        from aks.logical_candidates import generate

        specs = dict(r=Tile('x', 1), k=Tile('x', 2, 'reduction'))
        tensors = {'x': TensorType((128, 368, 368), 'bf16')}
        resources = NS(target=NS(sme_bits=512), workers=32, cache_bytes=768 << 10)
        rows = generate(specs, tensors, {}, resources)
        self.assertIn({'r': 96, 'k': 368}, [r['tiles'] for r in rows])
        self.assertLessEqual(len(rows), 16)
        for fixed in (dict(r=48), dict(k=80), dict(r=48, k=80)):
            options = generate(specs, tensors, fixed, resources)
            self.assertTrue(all(all(r['tiles'][name] == value for name, value in fixed.items())
                                for r in options))

    def test_middle_panel_requires_less_work_and_a_cache_fitting_private_plan(self):
        from aks.logical_candidates import middle_panel
        from aks.logical_complete_domain import refine_middle

        self.assertEqual(middle_panel(160, 8), 48)
        self.assertEqual(middle_panel(320, 16), 96)
        self.assertIsNone(middle_panel(31, 8))
        self.assertIsNone(middle_panel(16, 8))
        self.tensors['x'].shape = (320, 160)
        self.anchor['tiles'] = dict(r=32, k=192)
        self.base['physical_grid'] = [3, 4]
        option = dict(tiles=dict(r=96, k=160), compute_tasks=16, input_residency_bytes=1000)
        self.other.update(physical_grid=[2, 4], compute_tasks=8)
        for kind in ('vector_convert', 'memory_issue'):
            self.before.demands['compute:' + kind] = [80, 100]
            self.after.demands['compute:' + kind] = [70, 80]
        self.after.demands['compute:matrix_bf16'] = [48, 48]

        def select():
            with patch('aks.logical_complete_domain._inspect_execution', return_value=self.other), \
                 patch('aks.logical_complete_domain.extract', return_value=self.after):
                return refine_middle(self.entry, None, self.specs, ('r', 'k'), [self.anchor, option],
                                     self.anchor, self.tensors, self.base, self.before,
                                     {1: (None, (2, 4), None)}, [])
        self.assertEqual(select()['tiles'], option['tiles'])
        for changes in (dict(compute_tasks=2), dict(preparation={'domain_axes': [1]}),
                        dict(active_worker_workspace_bytes=7200), dict(physical_grid=[3, 4])):
            with self.subTest(changes=changes), patch.dict(self.other, changes):
                self.assertIsNone(select())
        with patch.dict(self.after.demands, {'compute:memory_issue': [75, 105]}):
            self.assertIsNotNone(select())
        with patch.dict(self.after.demands, {'compute:memory_issue': [101, 105]}):
            self.assertIsNone(select())
        with patch.dict(self.after.demands, {'compute:memory_issue': [20, 120]}):
            self.assertIsNone(select())
        with patch.dict(self.after.demands, {'compute:matrix_bf16': [32, 64]}):
            self.assertIsNone(select())

    def test_partial_worker_waves_require_wave_and_instruction_savings(self):
        from aks.logical_complete_domain import refine_middle
        self.tensors['x'].shape = (272, 304)
        self.entry.function.resources.workers = 32
        self.base.update(logical_grid=[9, 65], physical_grid=[5, 65])
        self.anchor['tiles'] = dict(r=32, k=304)
        middle = dict(tiles=dict(r=96, k=304), input_residency_bytes=1000, compute_tasks=195)
        self.other.update(physical_grid=[3, 65], compute_tasks=195)
        self.before.unknown = self.after.unknown = ()
        for kind in ('matrix_bf16', 'memory_issue', 'vector_convert', 'scalar_control'):
            self.before.demands['compute:' + kind] = (100, 100)
            self.after.demands['compute:' + kind] = (90, 90)

        def choose():
            return refine_middle(self.entry, None, self.specs, ('r', 'k'), [self.anchor, middle],
                                 self.anchor, self.tensors, self.base, None, {}, [])

        with patch('aks.logical_complete_domain._inspect_option',
                   side_effect=lambda entry, bound, index, *args: self.other if index == 1 else self.base), patch(
                   'aks.logical_complete_domain.extract',
                   side_effect=lambda plan: self.after if plan is self.other else self.before):
            self.assertEqual(choose()['reason'], 'wave-panel-work')
            self.after.unknown = ('0:unbounded',)
            self.assertIsNone(choose())
            self.after.unknown = ()
            self.before.unknown = ('0:unbounded',)
            self.assertIsNone(choose())
        self.tensors['x'].shape = (304, 304)
        self.base.update(logical_grid=[10, 33], physical_grid=[5, 33])
        with patch('aks.logical_complete_domain._inspect_option') as inspect:
            self.assertIsNone(choose())
            inspect.assert_not_called()

    def test_unavailable_alternative_does_not_invalidate_incumbent(self):
        with patch('aks.logical_complete_domain._inspect_execution', side_effect=ValueError('unsupported')):
            value = refine(self.entry,None,self.specs,('r','k'),[self.anchor,self.whole],
                           self.anchor,self.tensors,self.base,self.before,{1:(None,(1,4),None)},[])
        self.assertIsNone(value)

    def test_private_panel_requires_lower_wave_and_conversion_adjusted_work(self):
        from aks.logical_complete_domain import _private_panel
        workers = 32
        self.entry.function.resources.workers = workers
        whole = dict(r=272, k=304)
        full = dict(physical_grid=[1,79])
        ranked = [dict(tiles=dict(r=96,k=304), input_residency_bytes=1024)]
        panel = dict(physical_grid=[3,79], preparation=None, active_worker_workspace_bytes=2048)
        matrix, mem, conv = ('compute:'+k for k in ('matrix_bf16','memory_issue','vector_convert'))
        before = NS(unknown=(), demands={matrix:[60,60],mem:[20,40],conv:[15,15]})
        after = NS(unknown=(), demands={matrix:[55,55],mem:[17,31],conv:[19,19]})
        def choose():
            return _private_panel(self.entry,None,ranked,full,whole,'r',272,16,4096,{},[])
        with patch('aks.logical_complete_domain._inspect_option', return_value=panel), patch(
                'aks.logical_complete_domain.extract', side_effect=lambda p: before if p is full else after):
            self.assertEqual(choose()['tiles'], ranked[0]['tiles'])
            after.demands[conv] = [24,24]
            self.assertIsNone(choose())
            after.demands[conv] = [19,19]
            after.unknown = ('work',)
            self.assertIsNone(choose())
            after.unknown = ()
            panel['active_worker_workspace_bytes'] = 4096
            self.assertIsNone(choose())

    def test_equal_peak_rows_price_one_late_dispatch(self):
        from aks.logical_complete_domain import split_full_rows
        self.entry.function.resources.workers = 8
        self.tensors['x'].shape = (192, 96)
        self.anchor['tiles'] = dict(r=192, k=96)
        self.base.update(physical_grid=[1, 14], logical_grid=[1, 14])
        self.other.update(physical_grid=[3, 14], logical_grid=[3, 14])
        ranked = [dict(tiles=dict(r=w, k=96), input_residency_bytes=100)
                  for w in (192, 96, 64, 32)]
        self.before.unknown = self.after.unknown = ()
        self.before.demands = {'compute:' + k: (100, 100)
                               for k in ('matrix_bf16', 'memory_issue', 'vector_alu')}
        self.after.demands = dict(self.before.demands)
        self.after.demands['compute:vector_convert'] = (10, 10)
        def select():
            return split_full_rows(self.entry, None, self.specs, ('r','k'), ranked,
                                   self.anchor, self.tensors, self.base, self.before, {}, [])
        with patch('aks.logical_complete_domain._inspect_option', return_value=self.other) as inspect, patch(
                'aks.logical_complete_domain.extract', return_value=self.after):
            result = select()
            self.assertEqual(inspect.call_count, 1)
            self.assertEqual((result['reason'], result['tiles']['r'], result['panel_waves']),
                             ('delayed-task-row-split', 64, 6))
            for upper in (None, 200):
                with patch.dict(self.after.demands, {'compute:vector_convert': (0, upper)}):
                    self.assertIsNone(select())
            with patch.dict(self.other, active_worker_workspace_bytes=9000):
                self.assertIsNone(select())

    def test_full_row_split_prices_only_coarsest_safe_wave(self):
        from aks.logical_complete_domain import split_full_rows

        self.tensors['x'].shape = (128, 96)
        self.entry.function.resources.workers = 32
        self.anchor['tiles'] = dict(r=128, k=96)
        self.base.update(physical_grid=[1, 48], logical_grid=[1, 48])
        self.other.update(physical_grid=[2, 48], logical_grid=[2, 48])
        ranked = [dict(tiles=dict(r=w, k=96), input_residency_bytes=1000)
                  for w in (32, 64, 128)]
        self.before.unknown = self.after.unknown = ()
        for kind in ('matrix_bf16', 'vector_alu', 'scalar_control', 'memory_issue'):
            self.before.demands['compute:' + kind] = [80, 90]
            self.after.demands['compute:' + kind] = [65, 70]
        self.before.demands['compute:vector_convert'] = [6, 7]
        self.after.demands['compute:vector_convert'] = [7, 9]

        def select(axes=('r', 'k')):
            return split_full_rows(self.entry, None, self.specs, axes, ranked, self.anchor,
                                   self.tensors, self.base, self.before, {}, [])

        with patch('aks.logical_complete_domain._inspect_option', return_value=self.other) as inspect, patch(
                'aks.logical_complete_domain.extract', return_value=self.after):
            self.assertEqual(select()['tiles'], ranked[1]['tiles'])
            self.assertEqual(inspect.call_count, 1)
            self.assertEqual(inspect.call_args.args[2], 1)
            for name, bounds in (('scalar_control', [80, 91]), ('vector_alu', [75, 91]),
                                 ('memory_issue', [75, 80]), ('matrix_bf16', [70, 80]),
                                 ('vector_convert', [8, 16]), ('memory_issue', [70, None])):
                with self.subTest(name=name, bounds=bounds), patch.dict(
                        self.after.demands, {'compute:' + name: bounds}):
                    self.assertIsNone(select())
            with patch.dict(self.other, active_worker_workspace_bytes=7900):
                self.assertIsNone(select())
            with patch.dict(self.other, physical_grid=[1, 48]):
                self.assertIsNone(select())
            inspect.reset_mock()
            with patch.dict(self.base, logical_grid=[1, 64], physical_grid=[1, 64]):
                self.assertIsNone(select())
            self.assertIsNone(select(('r',)))
            inspect.assert_not_called()
