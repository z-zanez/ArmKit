"""Nonuniform packing shards preserve dependency groups and resource reports."""
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest

from aks import Schedule
from aks.preparation import SharedPreparationPlan
from aks.preparation_dependencies import preparation_groups
from aks.shared_launch import lower_shared
from test_cache_gemm_policy import graph
from test_auto_schedule import TARGET


def schedule(dtype):
    return Schedule(matrix_engine='sme',tile=(16,64,32),cache_block=(128,128,512),
                    threads=4,shared_packing=True,task_shape=(128,256),
                    bf16_mode='sme-standard' if dtype=='bf16' else 'strict')


class CachePreparationGraphTests(unittest.TestCase):
    def test_nonuniform_groups_wait_for_all_shards(self):
        for dtype in ('i8','f16','bf16'):
            stages = lower_shared(graph(256,512,1025,dtype),schedule(dtype),TARGET)
            groups = preparation_groups(stages)
            regions = stages.plan.to_dict()['preparations']
            self.assertEqual({g.count for g in groups[:len(regions)]},{1,2})
            self.assertEqual([i for g in groups for i in range(g.first,g.first+g.count)],
                             list(range(len(stages.producers)+len(stages.consumers))))
            for g in groups[len(regions):]:
                for task in range(g.first-len(stages.producers),g.first+g.count-len(stages.producers)):
                    self.assertEqual(g.parents,tuple(i for i,r in enumerate(regions)
                        if any(use['task']==task for use in r['consumers'])))
            data = stages.plan.to_dict()
            data['producer_tasks'][0]['shards'] += 1
            with self.assertRaisesRegex(ValueError,'metadata'):
                preparation_groups(replace(stages,plan=SharedPreparationPlan(json.dumps(data))))

    def test_resource_profile_uses_region_identity(self):
        from test_execution_profile import ExecutionProfileTests
        fixture = ExecutionProfileTests(); fixture.setUp()
        for dtype in ('i8','f16','bf16'):
            kernel = graph(256,512,1025,dtype)
            result = fixture.profile(kernel,schedule(dtype))
            stages = lower_shared(kernel,schedule(dtype),TARGET)
            capacities = {(g['producer']['task'],g['producer']['region']):g['size']
                          for g in stages.plan.to_dict()['preparations']}
            self.assertEqual([t['preparation_capacity_bytes'] for t in result['groups'][0]['tasks']],
                             [capacities[(s.task,s.region)] for s in stages.producers])


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','scheduled LX2 required')
class NativeCachePreparationGraphTests(unittest.TestCase):
    def test_ready_graph_matches_staged_with_fresh_inputs(self):
        import numpy as np
        from aks import CpuTopology, bfloat16_dtype
        from aks.pool import NativePool
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'cache-preparation-graph'
        compiler = Compiler(cache_dir=root/'cache')
        cpus = CpuTopology.host().select(4,policy='single-numa'); os.sched_setaffinity(0,cpus)
        rng = np.random.default_rng(25102533)
        with NativePool(4,cpus=cpus,compiler=compiler) as pool:
            for backend in ('llvm','c'):
                for dtype in ('i8','f16','bf16'):
                    storage = {'i8':np.int8,'f16':np.float16,'bf16':bfloat16_dtype()}[dtype]
                    values = dict(a=rng.integers(-3,4,(256,1025)).astype(storage),
                                  b=rng.integers(-3,4,(1025,512)).astype(storage))
                    exe = compiler.build(graph(256,512,1025,dtype),schedule=schedule(dtype),backend=backend,pool=pool)
                    output = np.empty((256,512),'i4' if dtype=='i8' else 'f4')
                    call = exe.prepare_launch(**values,outputs=(output,))
                    ready = pool.prepare_graph((call,),policy='ready')
                    for replay in range(2):
                        if replay: values['a'] *= -1
                        call(); expected = output.copy(); output.fill(0); ready()
                        np.testing.assert_array_equal(output,expected)
                    print('READY_CACHE_PASS',backend,dtype,flush=True)


if __name__ == '__main__': unittest.main()
