import unittest
from aks import Kernel, for_loop, input_tensor, select
from aks.logical_reduction_panel import _loop_contraction


class ScorePanelTests(unittest.TestCase):
    def graph(self, *, math=None, unrelated=False, weighted=True, same_sum=True):
        score = input_tensor('score', (3, 7))
        value = input_tensor('observable', (7, 5), 'bf16')
        mx = input_tensor('previous_max', (3,1))
        denom = input_tensor('previous_sum', (3,1))
        out = input_tensor('previous_numerator', (3,5))

        def update(i, old, total, acc, scores, values):
            block_max = ((scores*scores) if unrelated else scores).max(1,keepdims=True)
            maximum = select(block_max > old, block_max, old)
            p = (scores-maximum).exp(approximation=math)
            factor = (old-maximum).exp(approximation=math)
            contribution = (p if weighted else scores).cast('bf16') @ values
            return maximum, total*factor+(p if same_sum else scores).sum(1,keepdims=True), acc*factor+contribution

        return Kernel('panel', for_loop(3,(mx,denom,out),update,captures=(score,value)))

    def test_math_modes(self):
        for mode in (None,'nonpositive-table','nonpositive-linear'):
            with self.subTest(mode=mode):
                self.assertTrue(_loop_contraction(self.graph(math=mode),3,7))

    def test_operand_and_reduction_relationships(self):
        for fixture in (dict(unrelated=True),dict(weighted=False),dict(same_sum=False)):
            self.assertTrue(_loop_contraction(self.graph(**fixture),3,7))
        self.assertFalse(_loop_contraction(self.graph(),3,8))

    def test_contraction_in_an_unnormalized_recurrence(self):
        a = input_tensor('basis', (3, 7), 'bf16')
        b = input_tensor('coefficients', (7, 5), 'bf16')
        acc = input_tensor('state', (3, 5))
        def update(i, state, left, right):
            return state + left @ right
        graph = Kernel('accumulate', for_loop(3, (acc,), update, captures=(a, b)))
        self.assertTrue(_loop_contraction(graph, 3, 7))

    def test_cache_budget_and_grid_callback(self):
        from inspect import signature
        from types import SimpleNamespace as NS
        from unittest.mock import Mock, patch
        from aks import Tile
        from aks.logical_reduction_panel import select as choose

        bound = signature(lambda k: None).bind(7)
        specs = dict(k=Tile('v',0,'reduction'))
        ctx = NS(cache_bytes=2048, target=NS(sme_bits=512))
        fn = NS(backend='llvm',resources=ctx,_bind_artifact=Mock(return_value=(bound,None,())),
                _trace_bound=Mock(return_value=(self.graph(),None)))
        entry = NS(function=fn,_resolve=Mock(return_value=(2,)))
        profile = dict(matrices=[dict(dtype='bf16',shape=(3,5,7),invocations=4)],
                       counts=dict(matrix_fmas=420,tensor_elements_float=300,tensor_elements_integer=80,
                                   memory_read_capacity_bytes=512,memory_write_capacity_bytes=120))
        work = dict(matrices=[dict(dtype='bf16',shape=(3,5,13),invocations=2)],
                    counts=dict(matrix_fmas=390,tensor_elements_float=280,tensor_elements_integer=60,
                                memory_read_capacity_bytes=444,memory_write_capacity_bytes=120,loop_iterations=2))
        plan = dict(preparation=None,physical_grid=(2,),active_worker_workspace_bytes=400)
        def choose_panel(automatic=('k',)):
            return choose(entry,bound,specs,automatic,dict(k=7),dict(v=NS(shape=(13,5))),
                          (None,(2,),(self.graph(),None)),profile,[])
        with patch('aks.logical_reduction_panel.source_cost',return_value=work), \
                patch('aks.logical_reduction_panel.inspect_resources',return_value=plan):
            self.assertEqual(choose_panel()['tiles'], {'k':13})
            self.assertIsNone(choose_panel(()))
            ctx.cache_bytes = 680
            self.assertIsNone(choose_panel())
            ctx.cache_bytes = 700
            self.assertIsNotNone(choose_panel())
            entry._resolve.return_value = (1,)
            self.assertIsNone(choose_panel())

    def test_partial_widths_are_aligned_and_reduce_the_trip_count(self):
        from types import SimpleNamespace as NS
        from aks.logical_reduction_panel import _panel_widths
        for lanes in (4, 8, 16):
            ctx = NS(cache_bytes=768 << 10,target=NS(sme_bits=32*lanes))
            for depth in (1403, 2051, 3112):
                widths = list(_panel_widths(depth,32,32,128,ctx))
                partial = [p for p in widths if p != depth]
                self.assertEqual(len(partial),1)
                panel, = partial
                self.assertEqual(panel % lanes,0)
                self.assertLess((depth+panel-1)//panel,(depth+31)//32)
            self.assertEqual(list(_panel_widths(61,64,32,64,ctx)),[61])

    def test_partial_charges_invariant_reads_once_per_task(self):
        from inspect import signature
        from types import SimpleNamespace as NS
        from unittest.mock import Mock,patch
        from aks.logical_reduction_panel import _inspect, _invariant_read_bytes
        graph = self.graph()
        self.assertEqual(_invariant_read_bytes(graph),0)
        ctx = NS(cache_bytes=604,target=NS(sme_bits=512))
        fn = NS(resources=ctx,_bind_artifact=Mock(return_value=(None,None,())),
                _trace_bound=Mock(return_value=(graph,None)))
        entry = NS(function=fn,_resolve=Mock(return_value=(2,)))
        bound = signature(lambda k:None).bind(7)
        def profile(width, trips, elements):
            return dict(matrices=[dict(dtype='bf16',shape=(3,5,width),invocations=trips*2)],
                        counts=dict(matrix_fmas=840,tensor_elements_float=elements,
                                    memory_read_capacity_bytes=512,memory_write_capacity_bytes=120,
                                    loop_iterations=trips*2),visited_nodes=20)
        old,new = profile(7,4,320),profile(14,2,200)
        def inspect():
            return _inspect(entry,bound,dict(k=14),[],old,(2,),3,5,28,14)
        with patch('aks.logical_reduction_panel.source_cost',return_value=new), \
             patch('aks.logical_reduction_panel._invariant_read_bytes',return_value=32), \
             patch('aks.logical_reduction_panel.inspect_resources',return_value=dict(
                   preparation=None,physical_grid=(2,),active_worker_workspace_bytes=400)):
            self.assertEqual(inspect()['panel_io_capacity_bytes'],204)
            ctx.cache_bytes -= 1
            self.assertIsNone(inspect())
