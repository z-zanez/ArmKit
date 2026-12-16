"""Default packing follows worker reuse and explicit cache resources."""
from dataclasses import replace
from unittest.mock import patch
import unittest

from aks import ExecutionResources, Kernel, input_tensor
from aks.compiler_pipeline import plan_source
from aks.cache_gemm import candidate_schedule
from test_auto_schedule import TARGET, offline_compiler
from test_cache_gemm_policy import base, graph


class ParallelMatrixWorkingSetTests(unittest.TestCase):
    def test_fp32_resources_and_default_entry(self):
        compiler=offline_compiler()
        for shape in ((256,256,256),(512,512,512),(1024,1024,1024),
                      (2048,2048,2048),(128,4096,4096)):
            m,n,k=shape
            kernel=Kernel('plain',input_tensor('a',(m,k)) @ input_tensor('b',(k,n)))
            with patch('aks.cache_locality.private_l2_bytes',side_effect=AssertionError('offline cache query')):
                selected,_=plan_source(kernel,compiler,TARGET,'llvm',None,workers=32,
                    resources=ExecutionResources(TARGET,32,768*1024))
                unknown,_=plan_source(kernel,compiler,TARGET,'llvm',None,workers=32,
                    resources=ExecutionResources(TARGET,32,None))
            task=tuple(min(v or s,s) for v,s in zip(unknown.task_shape,(m,n)))
            self.assertEqual(selected.pack_rhs,4*k*sum(task)>768*1024)
            self.assertFalse(unknown.pack_rhs)
            explicit,_=plan_source(kernel,compiler,TARGET,'llvm',unknown,workers=32,
                resources=ExecutionResources(TARGET,32,768*1024))
            self.assertEqual(explicit,unknown)

    def test_cache_fits_worker_operands_not_only_microtile(self):
        for dtype in ('i8','f16','bf16'):
            itemsize=1 if dtype=='i8' else 2
            kernel=graph(2048,2048,2048,dtype=dtype)
            original=replace(base(dtype),task_shape=(256,512))
            selected=candidate_schedule(kernel,original,TARGET,768*1024)
            self.assertTrue(selected.cache_block)
            self.assertLessEqual(itemsize*2048*sum(original.tile[:2]),768*512)
            self.assertGreater(itemsize*2048*sum(original.task_shape),768*512)
            self.assertEqual(selected.task_shape,(256,512) if dtype=='i8' else (128,128))
            self.assertEqual(candidate_schedule(kernel,original,TARGET,16*1024*1024),original)

    def test_neighboring_dimensions_and_vector_widths(self):
        for bits in (128,256,512):
            lanes=bits//32
            target=replace(TARGET,sme_bits=bits,sve_bits=bits)
            for dtype in ('i8','f16','bf16'):
                for delta in (0,1,3):
                    kernel=graph(128*lanes-delta,128*lanes-delta,128*lanes+delta,dtype=dtype)
                    seed=replace(base(dtype),tile=(2*lanes,2*lanes,32),task_shape=(16*lanes,32*lanes))
                    selected=candidate_schedule(kernel,seed,target,48*1024*bits//32)
                    if selected.cache_block:
                        mc,nc,kc=selected.cache_block
                        itemsize=1 if dtype=='i8' else 2
                        budget=48*1024*bits//32
                        budget=budget*2//3 if dtype=='i8' else budget//2
                        self.assertLessEqual(itemsize*kc*(mc+nc)+4*mc*nc,budget)

    def test_cache_alignment_does_not_underfill_the_pool(self):
        for shape,task in (((128,4096,4096),(32,512)),((1536,1000,2048),(192,256))):
            selected=candidate_schedule(graph(*shape,dtype='i8'),
                replace(base('i8'),task_shape=task),TARGET,768*1024)
            self.assertTrue(selected.cache_block)
            m,n,_=shape;tm,tn=selected.task_shape
            self.assertGreaterEqual(((m+tm-1)//tm)*((n+tn-1)//tn),selected.threads)


if __name__=='__main__':unittest.main()
