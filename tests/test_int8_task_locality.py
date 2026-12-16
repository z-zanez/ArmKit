from dataclasses import replace
import json
import unittest
from unittest.mock import patch
from aks import ExecutionResources, Schedule
from aks.cache_gemm import candidate_schedule
from aks.compiler_pipeline import plan_source
from test_auto_schedule import TARGET, offline_compiler
from test_cache_gemm_policy import base, graph


class Int8TaskLocalityTests(unittest.TestCase):
    def test_narrow_tasks_fit_private_cache_and_worker_budget(self):
        for bits in (128,256,512):
            lanes=bits//32
            target=replace(TARGET,sme_bits=bits,sve_bits=bits)
            cache=48*1024*bits//32
            for short in (lanes+1,2*lanes,4*lanes-1):
                for shape in ((short,256*lanes),(256*lanes,short)):
                    seed=replace(base('i8'),tile=(2*lanes,2*lanes,32),
                                 task_shape=(0,8*lanes) if shape[0]==short else (8*lanes,0))
                    selected=candidate_schedule(graph(*shape,4096,dtype='i8'),seed,target,cache)
                    self.assertNotEqual(selected,seed)
                    self.assertFalse(selected.cache_block)
                    tm,tn=selected.task_shape
                    count=((shape[0]+tm-1)//tm)*((shape[1]+tn-1)//tn)
                    self.assertLessEqual(count,3*selected.threads)
                    self.assertGreaterEqual(count,selected.threads)
                    self.assertLessEqual(4096*(min(tm,shape[0])+min(tn,shape[1])),cache*3//4)
                    self.assertEqual(Schedule(**json.loads(json.dumps(selected.to_dict()))),selected)

    def test_microtile_tail_cost_and_aligned_history(self):
        seed=replace(base('i8'),task_shape=(0,256))
        for n in (4097,4113,4127):
            selected=candidate_schedule(graph(129,n,4099,dtype='i8'),seed,TARGET,768<<10)
            self.assertTrue(selected.cache_block)
        for dtype in ('f16','bf16'):
            seed=base(dtype)
            self.assertEqual(candidate_schedule(graph(129,4097,4099,dtype=dtype),seed,TARGET,768<<10),seed)
        selected=candidate_schedule(graph(2048,2048,2048,dtype='i8'),
            replace(base('i8'),task_shape=(256,512)),TARGET,768<<10)
        self.assertEqual(selected.cache_block,(256,256,512))
        self.assertEqual(selected.task_shape,(256,512))

    def test_small_k_tail_does_not_double_task_waves(self):
        seed=replace(base('i8'),task_shape=(32,272))
        for k in (4096,4097,4099):
            selected=candidate_schedule(graph(63,4097,k,dtype='i8'),seed,TARGET,768<<10)
            self.assertEqual(selected.task_shape,(64,64))

    def test_unknown_cache_explicit_schedule_and_small_work(self):
        kernel=graph(32,4096,4096,dtype='i8')
        seed=replace(base('i8'),task_shape=(0,128))
        for cache in (None,0,4096):
            self.assertEqual(candidate_schedule(kernel,seed,TARGET,cache),seed)
        for changed in (replace(seed,shared_packing=False),seed.child_schedule(),
                        replace(seed,cache_block=(32,128,64))):
            self.assertEqual(candidate_schedule(kernel,changed,TARGET,768<<10),changed)
        self.assertEqual(candidate_schedule(graph(32,64,64,dtype='i8'),seed,TARGET,768<<10),seed)
        compiler=offline_compiler()
        with patch('aks.cache_locality._private_l2_for_affinity',side_effect=AssertionError('host query')):
            selected,_=plan_source(kernel,compiler,TARGET,'llvm',None,workers=32,
                resources=ExecutionResources(TARGET,32,768<<10))
            explicit,_=plan_source(kernel,compiler,TARGET,'llvm',seed,workers=32,
                resources=ExecutionResources(TARGET,32,768<<10))
        self.assertEqual(explicit,seed)
        self.assertEqual(selected.task_shape,(32,64))


if __name__=='__main__':unittest.main()
