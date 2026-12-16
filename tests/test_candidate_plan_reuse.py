"""Complete candidate plans remain live to graph, grid and resource changes."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import gc
import unittest
import weakref
from unittest.mock import patch
import numpy as np
from aks import ExecutionResources,Schedule,TensorType,jit,program_id
from aks.candidate_plan_reuse import CandidatePlanCache,key
from aks.grid_budget import GridStorage,GridPlanningBudget
from aks.grid_source_candidates import source_grid_candidates
from test_auto_schedule import TARGET,offline_compiler

BIAS=1

def biased(values):
    return values+BIAS+program_id(0)


def compiler():
    value=offline_compiler()
    value.toolchain=SimpleNamespace(compiler='offline-clang',flags=())
    value._candidate_plans=CandidatePlanCache()
    return value


class CandidatePlanReuseTests(unittest.TestCase):
    def test_detached_values_lru_byte_limits_and_no_tensor_retention(self):
        cache=CandidatePlanCache()
        source={'nested':[{'value':(1,2)}]}
        cache.remember('first',source);source['nested'].clear()
        copy=cache.get('first');self.assertEqual(copy['nested'][0]['value'],(1,2))
        copy['nested'].clear();self.assertTrue(cache.get('first')['nested'])
        with patch('aks.candidate_plan_reuse._MAX_ENTRIES',2):
            cache.remember('second',{});cache.get('first');cache.remember('third',{})
            self.assertIsNone(cache.get('second'))
            self.assertIsNotNone(cache.get('first'))
        before=cache._bytes
        with patch('aks.candidate_plan_reuse._MAX_BYTES',4096):
            cache.remember('oversized',{'text':'x'*8192})
            self.assertIsNone(cache.get('oversized'))
            self.assertEqual(cache._bytes,before)
        array=np.zeros(4);ref=weakref.ref(array)
        cache.remember('array',{'array':array})
        self.assertIsNone(cache.get('array'))
        del array;gc.collect();self.assertIsNone(ref())
        with patch('aks.candidate_plan_reuse.os.getpid',return_value=cache._pid+1):
            self.assertIsNone(cache.get('first'));cache.remember('fork',{})
        self.assertIsNone(cache.get('fork'))

    def test_key_includes_complete_graph_and_execution_context(self):
        comp=compiler()
        fn=SimpleNamespace(compiler=comp,resources=ExecutionResources(TARGET,2,768<<10),
                           backend='c',schedule=None,policy=None)
        graph=SimpleNamespace(to_json=lambda:'graph with location A')
        storage=GridStorage(True,2,True)
        def make(**kw):
            return key(fn,kw.get('graph',graph),kw.get('returns',('none',())),
                       kw.get('grid',(4,)),kw.get('storage',storage),
                       kw.get('shared',True),kw.get('budget',None))
        original=make();self.assertIsInstance(original,str)
        variants=[make(graph=SimpleNamespace(to_json=lambda:'graph with location B')),
                  make(returns=('tuple',())),make(grid=(5,)),
                  make(storage=GridStorage(True,2,False)),make(shared=False),
                  make(budget=GridPlanningBudget(1<<20))]
        for attr,value in (('backend','llvm'),('schedule',Schedule(matrix_engine='sme',_column_exports=True)),
                           ('resources',ExecutionResources(TARGET,3,768<<10)),
                           ('resources',ExecutionResources(TARGET,2,512<<10))):
            with patch.object(fn,attr,value):variants.append(make())
        with patch.object(comp.toolchain,'flags',('-changed',)):variants.append(make())
        with patch.object(comp,'identity',{'version':'changed'}):variants.append(make())
        self.assertTrue(all(v!=original for v in variants))

    def test_normal_candidates_recheck_source_and_grid_but_reuse_plans(self):
        import aks.compiler_pipeline as pipeline
        global BIAS
        BIAS=1
        self.addCleanup(lambda:globals().update(BIAS=1))
        comp=compiler();extent=[2];grid=lambda _:tuple(extent)
        with jit(biased,compiler=comp,resources=ExecutionResources(TARGET,2,768<<10),backend='c') as fn:
            args=(np.arange(17,dtype='i4'),);ref=weakref.ref(args[0])
            with patch.object(pipeline,'plan_source',wraps=pipeline.plan_source) as planning:
                first,report=source_grid_candidates(fn[grid],args,{},limit=1)
                calls=planning.call_count;self.assertGreater(calls,0)
                again,replayed=source_grid_candidates(fn[grid],(np.zeros(17,'i4'),),{},limit=1)
                self.assertEqual(planning.call_count,calls);self.assertEqual(report,replayed)
                replayed['candidates'][0]['plan']['memory'].clear()
                clean=source_grid_candidates(fn[grid],args,{},limit=1)[1]
                self.assertEqual(clean,report)
                extent[0]=3
                changed=source_grid_candidates(fn[grid],args,{},limit=1)[1]
                self.assertGreater(planning.call_count,calls)
                self.assertNotEqual(changed['candidates'][0]['plan']['logical_grid'],
                                    report['candidates'][0]['plan']['logical_grid'])
                calls=planning.call_count;BIAS=7
                source=source_grid_candidates(fn[grid],args,{},limit=1)[1]
                self.assertGreater(planning.call_count,calls)
                self.assertNotEqual(source['candidates'][0]['plan']['graph_sha256'],
                                    changed['candidates'][0]['plan']['graph_sha256'])
            del args;gc.collect();self.assertIsNone(ref())

    def test_failed_plan_is_not_cached_and_custom_compiler_is_not_reused(self):
        from aks.runtime import Compiler
        class CustomCompiler(Compiler):pass
        value=CustomCompiler.__new__(CustomCompiler)
        fn=SimpleNamespace(compiler=value)
        self.assertIsNone(key(fn,None,None,None,None,None,None))
        comp=compiler()
        with jit(biased,compiler=comp,resources=ExecutionResources(TARGET,2,768<<10),backend='c') as fn:
            with patch('aks.compiler_pipeline.plan_source',side_effect=ValueError('temporary failure')):
                _,failed=source_grid_candidates(fn[1],(np.zeros(3,'i4'),),{},limit=1)
            self.assertEqual(failed['candidates'][0]['status'],'unsupported')
            _,ok=source_grid_candidates(fn[1],(np.zeros(3,'i4'),),{},limit=1)
            self.assertEqual(ok['candidates'][0]['status'],'inspected')
