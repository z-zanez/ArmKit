"""Cache-local prefix selection is structural and retains fallback layouts."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.cache_local_pointwise import select, select_schedule, uses_split
from test_auto_schedule import TARGET


class CacheLocalPointwiseTests(unittest.TestCase):
    def test_geometry_and_expression_scope(self):
        for bits in (128, 256, 512, 2048):
            target = replace(TARGET, sve_bits=bits)
            lanes = bits//32
            seed = Schedule(matrix_engine='sve', tile=(1, lanes, 1))
            for cache in (None, 32768, 65536, 131072):
                for n in (8*lanes-1, 8*lanes, 1024, 2048, 4096, 8192, 8193):
                    x, y = input_tensor('x', (n,)), input_tensor('y', (n,))
                    a = input_tensor('a', ())
                    for value, supported in ((x*a, True), (x*x, True), (x.abs(), True),
                                             (x+y, False), (x.sum(), False), (x.exp(), False)):
                        for backend in ('c','llvm','unsupported'):
                            got = select(Kernel('local',value), seed,target,backend,cache)
                            expected = bool(cache and backend in ('c','llvm') and supported
                                            and n>=8*lanes and n*8<=cache//2)
                            self.assertEqual(got!=seed,expected)
                            if expected:
                                self.assertEqual(got.vector_loop,'split-full')
                                self.assertEqual(got.tile,(1,4*lanes,1))

    def test_preserve_other_schedules_and_broadcasts(self):
        seed=Schedule(matrix_engine='sve',tile=(1,16,1))
        x=input_tensor('x',(2,1024))
        y=input_tensor('y',(1,1024))
        for other in (replace(seed,threads=2),replace(seed,math_mode='fast'),
                      replace(seed,vector_loop='split'),replace(seed,tile=(1,32,1))):
            self.assertIs(select(Kernel('control',x*.5),other,TARGET,'c',32768),other)
        self.assertIs(select(Kernel('broadcast',x+y),seed,TARGET,'c',32768),seed)
        self.assertIs(select(Kernel('wide',input_tensor('z',(2,1025))*.5),seed,TARGET,'c',32768),seed)

    def test_host_cache_failure_and_foreign_target(self):
        seed=Schedule(matrix_engine='sve',tile=(1,16,1))
        graph=Kernel('host',input_tensor('x',(1025,))*.5)
        with patch('aks.target.Target.host',return_value=TARGET), \
                patch('os.sched_getaffinity',return_value={1},create=True), \
                patch('aks.cache_local_pointwise.local_l1',side_effect=OSError('unavailable')):
            self.assertIs(select_schedule(graph,seed,TARGET,'c'),seed)
        with patch('aks.target.Target.host',return_value=replace(TARGET,sve_bits=256)), \
                patch('os.sched_getaffinity',create=True), \
                patch('aks.cache_local_pointwise.local_l1',side_effect=AssertionError('foreign cache')):
            self.assertIs(select_schedule(graph,seed,TARGET,'c'),seed)

    def test_prefix_tail_and_preserved_direct_reads(self):
        from llvmlite import binding
        for n in (128,129,1024,1025,1040,2048):
            graph=Kernel('tail',input_tensor('x',(n,))*.5)
            seed=Schedule(matrix_engine='sve',tile=(1,16,1))
            chosen=select(graph,seed,TARGET,'c',32768)
            self.assertTrue(uses_split(graph,chosen,16))
            program=lower_sve(graph,chosen,TARGET)
            c=VectorCEmitter().emit(program)
            self.assertIn('svptrue_b32',c)
            self.assertIn('gather',c)
            binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
        small=Kernel('small',input_tensor('x',(67,))+.5)
        self.assertFalse(uses_split(small,replace(seed,tile=(1,64,1),vector_loop='split-full'),16))

    def test_source_planning_only_uses_host_cache_for_native_calls(self):
        from aks.jit import _plan_source
        from aks.runtime import Compiler
        graph = Kernel('host_policy', input_tensor('x', (1025,)) * .5)
        compiler = Compiler()
        for backend in ('llvm', 'c'):
            with patch('aks.cache_local_pointwise.select_schedule',
                       side_effect=lambda k, s, t, b: select(k, s, t, b, 32768)) as query:
                offline, _ = _plan_source(graph, compiler, TARGET, backend, None,
                                           allow_host_queries=False)
                query.assert_not_called()
                native, _ = _plan_source(graph, compiler, TARGET, backend, None)
                query.assert_called_once()
                self.assertEqual(offline.vector_loop, 'masked')
                self.assertEqual(native.vector_loop, 'split-full')


if __name__=='__main__':
    unittest.main()
