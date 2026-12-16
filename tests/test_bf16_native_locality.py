"""Native BF16 packing/locality defaults preserve numerical and explicit policy."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.auto_schedule import _default_schedule, _default_serial_preparation
from aks.jit import _plan_source
from test_auto_schedule import TARGET, offline_compiler


class NativeBF16LocalityTests(unittest.TestCase):
    def test_single_row_tile_limits_rhs_preparation(self):
        for bits in (256, 512):
            target = replace(TARGET, sve_bits=bits, sme_bits=bits)
            lanes = bits // 32
            for dtype in ('f16', 'bf16'):
                a = input_tensor('a', (lanes-1, 4*lanes+1), dtype)
                weights = input_tensor('weights', (13*lanes+1, 4*lanes+1), dtype)
                graph = Kernel('thin', a @ weights.T)
                for backend in ('llvm', 'c'):
                    compiler = offline_compiler()
                    options = dict(compiler=compiler, target=target, backend=backend)
                    base = _default_schedule(graph, **options)
                    selected, stages = _plan_source(graph, compiler, target, backend, None)
                    self.assertIsNone(stages)
                    self.assertEqual(selected.panel_columns, selected.tile[1])
                    self.assertEqual(selected.bf16_mode, base.bf16_mode)
                    size = compiler.inspect(graph, schedule=selected, target=target,
                                            backend=backend).workspace_bytes
                    self.assertLess(size, compiler.inspect(graph, schedule=base, target=target,
                                                           backend=backend).workspace_bytes)
                    self.assertEqual(_default_serial_preparation(graph, base, allow_panels=False,
                                                                 **options), base)
                    self.assertEqual(_plan_source(graph, compiler, target, backend, base),
                                     (base, None))

    def test_plain_product_preparation_and_explicit_override(self):
        compiler=offline_compiler()
        graph=Kernel('locality',input_tensor('a',(1536,512),'bf16') @ input_tensor('b',(512,1536),'bf16'))
        for backend in ('llvm','c'):
            options=dict(compiler=compiler,target=TARGET,backend=backend)
            initial=_default_schedule(graph,**options)
            with patch('aks.cache_locality.private_l2_bytes',return_value=768*1024):
                candidate=_default_serial_preparation(graph,initial,**options)
                self.assertEqual(candidate,replace(initial,za_pack=True,tile=(32,32,512),tile_group=(4,4)))
                self.assertEqual(_plan_source(graph,compiler,TARGET,backend,initial),(initial,None))
            with patch('aks.cache_locality.private_l2_bytes',return_value=None):
                ungrouped=_default_serial_preparation(graph,initial,**options)
                self.assertEqual(ungrouped,replace(candidate,tile_group=()))

    def test_tail_full_k_and_exclusions(self):
        compiler=offline_compiler()
        options=dict(compiler=compiler,target=TARGET,backend='llvm')
        dot=input_tensor('a',(257,129),'bf16') @ input_tensor('b',(129,511),'bf16')
        graph=Kernel('tail',dot)
        initial=_default_schedule(graph,**options)
        candidate=_default_serial_preparation(graph,initial,**options)
        self.assertTrue(candidate.za_pack)
        self.assertEqual(candidate.tile[2],160)
        self.assertEqual(candidate.bf16_mode,initial.bf16_mode)
        for changes in (dict(threads=2),dict(direct_rhs=True),dict(k_pipeline=True),
                        dict(tile_group=(2,2)),dict(panel_rows=32),dict(panel_columns=64)):
            custom=replace(initial,**changes)
            self.assertEqual(_default_serial_preparation(graph,custom,**options),custom)
        epilogue=Kernel('epilogue',dot+input_tensor('bias',(511,),'f32'))
        self.assertEqual(_default_serial_preparation(epilogue,initial,**options),initial)
        tiny=Kernel('tiny',input_tensor('a',(16,16),'bf16') @ input_tensor('b',(16,16),'bf16'))
        seed=_default_schedule(tiny,**options)
        self.assertEqual(_default_serial_preparation(tiny,seed,**options),seed)


if __name__=='__main__':
    unittest.main()
