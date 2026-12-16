import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from aks.logical_stream_panel import _independent_panel, select


class StreamPanelTests(unittest.TestCase):
    def test_independent_batched_panels(self):
        resources = NS(workers=32, cache_bytes=768 << 10, target=NS(sme_bits=512))
        specs = {'r': NS(tensor='x', axis=1, kind='parallel'),
                 'k': NS(tensor='y', axis=1, kind='reduction')}
        def panel(n, matrices, itemsize=4):
            item = NS(shape=(96, n, 64), dtype=NS(itemsize=itemsize))
            return _independent_panel(specs, dict(x=item, y=item), dict(r=256, k=256),
                                      'r', 'k', dict(counts={'loop_iterations': 100},
                                                     matrices=matrices), resources)
        self.assertEqual(panel(2304, [{}, {}])['tiles'], dict(r=128, k=128))
        deep = panel(5376, [{}, {}])
        self.assertEqual(deep['tiles'], dict(r=192, k=256))
        self.assertLessEqual(deep['working_set_bytes'], resources.cache_bytes * 5 // 8)
        self.assertEqual(deep['fallback']['tiles'], dict(r=128, k=256))
        self.assertEqual(deep['extra_rows'], 0)
        self.assertEqual(panel(3584, [{}, {}])['tiles'], dict(r=128, k=256))
        uses = [dict(shape=(256, 256, 64)), dict(shape=(256, 64, 256))]
        self.assertEqual(panel(4864, uses)['tiles'], dict(r=192, k=256))
        self.assertEqual(panel(4864, uses[:1] * 2)['tiles'], dict(r=128, k=256))
        self.assertEqual(panel(2304, uses)['tiles'], dict(r=256, k=128))
        half_uses = [dict(mat, dtype='bf16') for mat in uses]
        self.assertEqual(panel(1792, half_uses, itemsize=2)['tiles'], dict(r=32, k=1792))
        self.assertEqual(panel(2048, half_uses, itemsize=2)['tiles'], dict(r=32, k=1024))
        self.assertEqual(panel(2816, half_uses, itemsize=2)['tiles'], dict(r=128, k=256))
        self.assertEqual(panel(3072, half_uses, itemsize=2)['tiles'], dict(r=64, k=512))
        padded = panel(6400, [{}, {}])
        self.assertEqual(padded['tiles'], dict(r=192, k=256))
        self.assertEqual(padded['extra_rows'], 128)
        self.assertEqual(panel(4224, [{}, {}])['tiles'], dict(r=128, k=128))
        self.assertEqual(panel(2560, [{'dtype':'bf16'}]*2)['tiles'], dict(r=64, k=256))
        half = panel(2560, [{'dtype':'bf16'}]*2, itemsize=2)
        self.assertEqual(half['tiles'], dict(r=64, k=512))
        self.assertEqual(half['fallback']['tiles'], dict(r=64, k=256))
        self.assertLessEqual(half['working_set_bytes'], resources.cache_bytes // 2)
        self.assertEqual(panel(1792, [{'dtype':'bf16'}]*2, itemsize=2)['tiles'], dict(r=64, k=256))
        self.assertIsNone(panel(1024, [{}, {}]))
        self.assertIsNone(panel(2304, [{}]))
        self.assertIsNone(panel(2304, [{}, {'dtype':'bf16'}]))

    def test_full_reduction_panel_requires_materialized_axes_and_cache_headroom(self):
        resources = NS(workers=32, cache_bytes=768 << 10, target=NS(sme_bits=512))
        specs = {'r': NS(tensor='x', axis=1, kind='parallel'),
                 'k': NS(tensor='y', axis=1, kind='reduction')}
        anchor = dict(r=128, k=128)
        def choose(m, k, materialized=True, itemsize=4):
            tensors = {name: NS(shape=(64, extent, 64), dtype=NS(itemsize=itemsize))
                       for name, extent in [('x', m), ('y', k)]}
            output = (128, 128, 64) if materialized else (128, 16, 64)
            work = dict(counts={'loop_iterations': 10}, matrices=[
                dict(shape=output, dtype='bf16' if itemsize == 2 else 'f32'),
                dict(shape=(128, 64, 128), dtype='bf16' if itemsize == 2 else 'f32')])
            candidate = _independent_panel(specs, tensors, anchor, 'r', 'k', work, resources)
            return candidate['tiles'] if candidate else None
        self.assertEqual(choose(384, 352), dict(r=64, k=352))
        self.assertEqual(choose(448, 448), dict(r=32, k=448))
        self.assertEqual(choose(384, 512), dict(r=32, k=512))
        self.assertEqual(choose(384, 512, itemsize=2), dict(r=64, k=512))
        self.assertEqual(choose(480, 480, itemsize=2), dict(r=96, k=480))
        self.assertEqual(choose(384, 480, itemsize=2), dict(r=96, k=480))
        self.assertEqual(choose(416, 416, itemsize=2), dict(r=32, k=416))
        self.assertEqual(choose(352, 352, itemsize=2), dict(r=128, k=352))
        self.assertEqual(choose(640, 640, itemsize=2), dict(r=32, k=640))
        self.assertIsNone(choose(384, 352, materialized=False))
        self.assertIsNone(choose(383, 352))
        self.assertIsNone(choose(352, 384, itemsize=2))
        self.assertIsNone(choose(128, 128))
        self.assertEqual(choose(864, 896), dict(r=32, k=448))
        self.assertIsNone(choose(864, 896, materialized=False))
        self.assertIsNone(choose(865, 896))

    def test_shared_inputs_require_pressure_and_an_exact_panel(self):
        from aks.logical_stream_panel import shared_input_panel
        context = NS(cache_bytes=768 << 10, workers=32, target=NS(sme_bits=512))
        entry = NS(function=NS(backend='llvm', resources=context))
        specs = {key: NS(kind=kind,axis=1,tensor=key) for key,kind in
                 [('r','parallel'),('k','reduction')]}
        def choose(n, heads=64, dtype="f32"):
            x = NS(shape=(heads,n,64), dtype=NS(itemsize=4 if dtype=="f32" else 2))
            trace = (None,(n//32,heads))
            work = dict(matrices=[{'dtype':dtype}]*2,counts={'loop_iterations': 1})
            with patch('aks.logical_stream_panel._confirm',
                       side_effect=lambda entry,bound,panel,*args: panel['tiles']):
                return shared_input_panel(entry,None,specs,tuple(specs),dict(r=32,k=n),
                                          dict(r=x,k=x),trace,work,[])
        self.assertIsNone(choose(800))
        self.assertEqual(choose(960),dict(r=160,k=160))
        self.assertEqual(choose(1024),dict(r=128,k=256))
        self.assertIsNone(choose(960,heads=4))
        self.assertIsNone(choose(1600,dtype="bf16"))

    def choice(self, *, rows=32, cache=1 << 19, grid=(128, 1), other_fmas=100):
        resources = NS(workers=32, cache_bytes=cache, target=NS(sme_bits=512))
        function = Mock(backend='llvm', resources=resources)
        entry = Mock(function=function)
        entry._resolve.return_value = grid
        function._bind_artifact.return_value = ((), None, ())
        function._trace_bound.return_value = ('graph',)
        bound = Mock(args=(), kwargs={})
        bound.signature.bind.return_value.arguments = {}
        tensors = {'x': NS(shape=(4096, 128), dtype=NS(itemsize=2)),
                   'y': NS(shape=(16384, 128), dtype=NS(itemsize=2))}
        specs = {'r': NS(kind='parallel', tensor='x', axis=0),
                 'k': NS(kind='reduction', tensor='y', axis=0)}
        work = {'counts': {'loop_iterations': 16, 'matrix_fmas': 100},
                'matrices': [{'dtype': 'bf16'}]}
        def ranking(*args, fixed, **kwargs):
            return [{'tiles': fixed, 'working_set_bytes': fixed['k'] * 1024}]
        with patch('aks.logical_stream_panel.rank', side_effect=ranking), patch(
                'aks.logical_stream_panel.source_cost', return_value={'counts': {'matrix_fmas': other_fmas}}):
            return select(entry, bound, specs, ('r','k'), {'r': rows,'k': 256}, tensors,
                          (None,(4096 // rows, 1)), work, [])

    def test_only_shorten_streamed_axis(self):
        self.assertEqual(self.choice()['tiles'], {'r': 32,'k': 128})

    def test_retain_grid_and_bound_work(self):
        self.assertIsNone(self.choice(rows=64))
        self.assertIsNone(self.choice(cache=1 << 20))
        self.assertIsNone(self.choice(grid=(64, 2)))
        self.assertIsNone(self.choice(other_fmas=101))

    def test_single_trip_removes_only_dominated_legal_work(self):
        from aks.logical_stream_panel import unpadded_single_trip
        specs = {'k': NS(kind='reduction', tensor='x', axis=0)}
        tensors = {'x': NS(shape=(17,))}
        anchor, exact = {'k': 32}, {'k': 17}
        ranked = [dict(tiles=exact, cache_fit=True, working_set_bytes=1024)]
        bound = Mock(args=(), kwargs={})
        entry = Mock()
        entry._resolve.return_value = (9,)
        entry.function._bind_artifact.return_value = ((), None, ())
        entry.function._trace_bound.return_value = ('graph',)
        def profile(k, dtype):
            return dict(visited_nodes=40 if k==32 else 38,
                        matrices=[dict(shape=(8, 8, k), dtype=dtype, invocations=9)],
                        counts=dict(matrix_fmas=8*8*k*9))
        def select(dtype, axes=('k',), extra=0, eliminate=True):
            smaller = profile(17, dtype)
            if not eliminate:
                smaller['visited_nodes'] = profile(32, dtype)['visited_nodes']
            smaller['counts']['view_division_elements'] = extra
            with patch('aks.logical_stream_panel.source_cost', return_value=smaller):
                return unpadded_single_trip(entry, bound, specs, axes, anchor, ranked, tensors,
                                            (None, (9,)), profile(32, dtype), [])
        self.assertEqual(select('f32')['tiles'], exact)
        self.assertIsNone(select('f32', axes=()))
        self.assertIsNone(select('f32', extra=128))
        self.assertIsNone(select('f32', eliminate=False))
        self.assertIsNone(select('bf16'))
        entry._resolve.return_value = (18,)
        self.assertIsNone(select('f32'))


class IntermediateCapacityTests(unittest.TestCase):
    def test_narrowing_requires_the_same_grid_fmas_and_visible_traffic(self):
        from aks.logical_stream_panel import narrower_intermediate
        from aks.grid_context import grid_scope
        specs = {key: NS(kind=kind, axis=1, tensor=key)
                 for key, kind in [('r', 'parallel'), ('k', 'reduction')]}
        shape = NS(shape=(64, 896, 24))
        bound = Mock(args=(), kwargs={}, arguments={'r': shape, 'k': shape})
        fn = Mock(backend='llvm', resources=NS(cache_bytes=512 << 10, workers=32, target=NS(sme_bits=512)))
        entry = Mock(function=fn)
        entry._resolve.return_value = (4, 64)
        fn._bind_artifact.return_value = ((), None, ())
        fn._trace_bound.return_value = ('example', ())
        bound.signature.bind.side_effect = lambda: NS(args=(), kwargs={}, arguments={})
        tiles = dict(r=224, k=224)
        def profile(width, dtype=None):
            # FP32 is the implicit dtype in serialized source work.
            extra = {'dtype': dtype} if dtype else {}
            return dict(matrices=[dict(shape=(224, width, 24), **extra),
                                  dict(shape=(224, 48, width), **extra)],
                        counts=dict(loop_iterations=8, matrix_fmas=1700,
                                    memory_read_capacity_bytes=8900, memory_write_capacity_bytes=120))
        for change in ('none', 'fmas', 'reads', 'writes', 'precision', 'unrelated'):
            old, new = profile(224), profile(112)
            if change in ('fmas', 'reads', 'writes'):
                key = {'fmas':'matrix_fmas','reads':'memory_read_capacity_bytes',
                       'writes':'memory_write_capacity_bytes'}[change]
                new['counts'][key] += 1
            if change == 'precision':
                new = profile(112, 'bf16')
            if change == 'unrelated':
                new['matrices'][-1]['shape'] = (224, 48, 31)
            with patch('aks.logical_stream_panel.source_cost', side_effect=(old,new)), grid_scope((4,64)):
                result = narrower_intermediate(entry,bound,specs,tuple(specs),tiles,[])
            if change == 'none':
                self.assertEqual(result['tiles'], dict(r=224,k=112))
            else:
                self.assertIsNone(result, change)
        self.assertIsNone(narrower_intermediate(entry,bound,specs,('r',),tiles,[]))
        # The old intermediate still exceeds the cache budget, but the
        # excess is smaller than the accumulator revisited by an extra trip.
        fn.resources.cache_bytes = 768 << 10
        with patch('aks.logical_stream_panel.source_cost', return_value=profile(224)), grid_scope((4,64)):
            self.assertIsNone(narrower_intermediate(entry,bound,specs,tuple(specs),tiles,[]))
