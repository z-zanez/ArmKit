"""Grid tuning must preserve the declared single-domain execution budget."""
import unittest
import os
from unittest.mock import patch

import numpy as np
from aks import ExecutionResources,Schedule,TuningConfig,jit,program_id
from test_auto_schedule import TARGET,offline_compiler


def add_coordinate(x):
    return x+program_id(0)


class GridTuningResourceTests(unittest.TestCase):
    def test_declared_workers_bound_pool_request_before_any_native_build(self):
        class StopBeforePool(RuntimeError): pass
        for tasks in (1,8,256):
            with jit(add_coordinate,compiler=offline_compiler(),
                     resources=ExecutionResources(TARGET,2,768<<10),backend='c') as fn:
                inputs=np.ones((3,),'i4')
                reference=np.stack([inputs+i for i in range(tasks)])
                with patch('os.sched_getaffinity',return_value=set(range(128)),create=True), \
                     patch.object(fn,'_get_pool',side_effect=StopBeforePool) as get_pool, \
                     self.assertRaises(StopBeforePool):
                    fn[tasks].tune(inputs,reference=reference,rtol=0,atol=0,
                        environment={'scope':'resource-preflight'},
                        configurations=(TuningConfig(Schedule(),'c'),),
                        tuning={'rounds':2,'repetitions':1})
                get_pool.assert_called_once_with(min(tasks,2))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeGridTuningResourceTests(unittest.TestCase):
    def test_explicit_domain_tunes_and_replays_with_larger_host_affinity(self):
        from pathlib import Path
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'resource-tuning-cache')
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='single-numa'),compiler=compiler) as pool:
            resources=ExecutionResources(pool.target,2,768<<10)
            with jit(add_coordinate,compiler=compiler,pool=pool,resources=resources,backend='c') as fn:
                x=np.arange(3,dtype='i4')
                reference=np.stack([x+i for i in range(8)])
                result=fn[8].tune(x,reference=reference,rtol=0,atol=0,
                    environment={'scope':'explicit-domain-native'},
                    configurations=tuple(TuningConfig(Schedule(),b) for b in ('c','llvm')),
                    tuning={'rounds':2,'warmups':1,'repetitions':1})
                try:
                    self.assertEqual(len(result.report['request']['context']['pool_cpus']),2)
                    self.assertTrue(all(r['status']=='measured' for r in result.report['candidates']),result.report)
                    np.testing.assert_array_equal(result.call(),reference)
                    with result.compiled.prepare(x+7) as call:
                        np.testing.assert_array_equal(call(),reference+7)
                finally: result.call.close()
