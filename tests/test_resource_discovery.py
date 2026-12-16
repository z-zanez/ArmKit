"""Bounded joint compute/packing/partition discovery, without hardcoded shapes."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Target, input_tensor, plan_schedules, tune_auto
from test_auto_schedule import TARGET, offline_compiler
from test_preparation import matrix


class ResourceDiscoveryTests(unittest.TestCase):
    def plan(self, kernel, **options):
        return plan_schedules(kernel,compiler=offline_compiler(),target=TARGET,**options)

    def test_bounded_joint_space_with_real_emitters(self):
        for backend in ('llvm','c'):
            for shape in ((1536,1536,512),(3072,384,384),(33,65,17)):
                plan = self.plan(matrix('f32',shape),backend=backend,threads=16,search_space='resource-aware')
                self.assertLessEqual(len(plan.report['candidates']),39)
                old = [r for r in plan.report['candidates']
                       if r['configuration']['schedule'].get('load_ahead', 0) != 2]
                self.assertLessEqual(len(old),36)
                self.assertLessEqual(len(plan.report['candidates']) - len(old),3)
                configs = plan.configurations
                serial = [c for c in configs if c.schedule.threads==1 and not c.schedule.k_pipeline]
                parallel = [c for c in configs if c.schedule.threads==16]
                self.assertEqual(len(serial),6)
                self.assertEqual(configs[:6],tuple(serial))
                self.assertTrue(parallel)
                self.assertEqual({c.schedule.shared_packing for c in parallel},{False,True})
                self.assertEqual({c.schedule.streaming_packing for c in parallel},{False,True})
                self.assertEqual({c.schedule.pack_rhs for c in parallel},{False,True})
                self.assertEqual({c.schedule.task_policy for c in parallel},{'static'})
                self.assertTrue(all(c.schedule.task_shape for c in parallel))
                self.assertEqual(plan.report['task_geometry'],dict(version=1,waves=[1]))
                self.assertTrue(plan.report['search_space']['fp32_dataflows'])
                self.assertEqual(len(configs),len(set(configs)))
                self.assertTrue(all(r['status']=='eligible' for r in plan.report['candidates']))

    def test_defaults_single_worker_and_explicit_no_grid(self):
        graph = matrix('f32',(65,97,31))
        self.assertEqual(self.plan(graph,threads=4).report,
                         self.plan(graph,threads=4,task_waves=(),search_space='basic').report)
        for options in (dict(threads=1),dict(threads=16,task_waves=())):
            plan = self.plan(graph,search_space='resource-aware',**options)
            self.assertEqual(len(plan.configurations),9)
            self.assertEqual(sum(c.schedule.load_ahead != 2 for c in plan.configurations),8)
            self.assertTrue(all(c.schedule.threads==1 for c in plan.configurations))
        for bad in ('fast',None,True,{}):
            with self.assertRaisesRegex(ValueError,'search_space'): self.plan(graph,search_space=bad)

    def test_other_types_keep_numerical_contract_and_basic_candidates(self):
        for dtype in ('i8','f16','bf16'):
            graph = matrix(dtype,(19,35,13))
            for mode in (('strict','sme-standard') if dtype=='bf16' else ('strict',)):
                basic = self.plan(graph,threads=2,bf16_mode=mode)
                resource = self.plan(graph,threads=2,bf16_mode=mode,search_space='resource-aware')
                self.assertEqual(basic.configurations,resource.configurations)
                self.assertEqual(basic.report['candidates'],resource.report['candidates'])
                self.assertFalse(resource.report['search_space']['fp32_dataflows'])
        graph = Kernel('pointwise',input_tensor('x',(19,35)).tanh())
        self.assertEqual(self.plan(graph,threads=4).configurations,
                         self.plan(graph,threads=4,search_space='resource-aware').configurations)

    def test_target_gating_and_workspace_checks(self):
        graph = matrix('f32',(65,97,31))
        for target in (Target('aarch64-linux-gnu'),Target('aarch64-linux-gnu',features=('sve',),sve_bits=256)):
            plan = plan_schedules(graph,compiler=offline_compiler(),target=target,
                                  threads=4,search_space='resource-aware')
            self.assertTrue(plan.configurations)
            self.assertFalse(any(c.schedule.matrix_engine=='sme' for c in plan.configurations))
        plan = self.plan(graph,threads=4,search_space='resource-aware',workspace_limit=0)
        self.assertTrue(any(r['status']=='workspace-skipped' for r in plan.report['candidates']))
        for row in plan.report['candidates']:
            if row['status']=='eligible': self.assertEqual(row['estimate']['workspace_bytes'],0)

    def test_wrapper_uses_joint_space_and_records_policy(self):
        a,b = input_tensor('a',('M','K')),input_tensor('b',('K','N'))
        graph = Kernel('symbolic',a@b)
        inputs = dict(a=np.ones((33,17),'f4'),b=np.ones((17,65),'f4'))
        with patch('aks.auto_schedule.tune',return_value='selected') as tuner:
            result = tune_auto(graph,inputs,compiler=offline_compiler(),target=TARGET,
                pool=SimpleNamespace(cpus=tuple(range(16))),search_space='resource-aware',
                reference=(),rtol=0,atol=0,environment={'memory':'test'})
        self.assertEqual(result,'selected')
        args,options = tuner.call_args
        self.assertTrue(args[0].is_concrete)
        self.assertNotIn('search_space',options)
        plan = options['environment']['aks_schedule_discovery']
        self.assertEqual(plan['search_space'],dict(name='resource-aware',version=1,fp32_dataflows=True))
        self.assertTrue(any(c.schedule.threads==16 and c.schedule.streaming_packing for c in args[2]))


if __name__=='__main__': unittest.main()
