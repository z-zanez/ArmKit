"""Mixed budgets and automatic discovery under the existing hard deadline."""
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, TuningConfig, input_tensor, tune_isolated
from aks.isolated_tuning import _candidate_cpus, _supervise
from aks.pool import NativePool
from aks.runtime import Compiler


class IsolatedBudgetPlanningTests(unittest.TestCase):
    def test_explicit_maximum_and_automatic_cpu_budget(self):
        choices=tuple(TuningConfig(Schedule(threads=n)) for n in (2,4,1))
        self.assertEqual(_candidate_cpus(choices,None,(2,4,6,8,10)),((2,4,6,8),True))
        self.assertEqual(_candidate_cpus(choices,(8,6,4,2),(2,4,6,8)),((8,6,4,2),True))
        self.assertEqual(_candidate_cpus(None,None,(2,4,6,8)),((2,),True))
        self.assertEqual(_candidate_cpus(None,(8,4),(2,4,6,8)),((8,4),True))
        self.assertEqual(_candidate_cpus((choices[-1],),None,(2,4)),((2,),False))

    def test_invalid_affinity_never_expands_allocation(self):
        choices=(TuningConfig(Schedule(threads=4)),)
        for configs,cpus in ((choices,None),(choices,(2,4)),(None,()),(None,(2,2)),(None,(2,7)),(None,(True,2))):
            with self.assertRaises(ValueError): _candidate_cpus(configs,cpus,(2,4,6))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm job required')
class NativeIsolatedBudgetTests(unittest.TestCase):
    def setUp(self):
        if len(os.sched_getaffinity(0))<4: self.skipTest('needs four CPUs')
        self.root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'isolated-worker-budgets'
        self.root.mkdir(parents=True,exist_ok=True)
        self.compiler=Compiler(cache_dir=self.root/'caller-cache')
        self.cpus=tuple(sorted(os.sched_getaffinity(0))[:4])

    def options(self,name,reference):
        return dict(directory=self.root/name,compiler=self.compiler,reference=reference,
            rtol=2e-4,atol=2e-5,environment={'scope':'isolated-budget-correctness-only'},
            cpus=self.cpus,max_seconds=180,tuning={'rounds':2,'repetitions':1,'warmups':0,'policy':None})

    def search(self,*args,**kwargs):
        # Exercise the complete isolated search without treating unchanged
        # numerical code as another performance experiment.
        def supervise(command,seconds,log,**kwargs):
            command=list(command)
            command[3]=command[3].replace('_worker()',
                "from unittest.mock import patch; from itertools import count; "
                "clock=patch('aks.tuning.time.perf_counter_ns',side_effect=count(1,1000)); clock.start(); _worker()")
            return _supervise(command,seconds,log,**kwargs)
        with patch('aks.isolated_tuning._supervise',side_effect=supervise):
            return tune_isolated(*args,**kwargs)

    def test_mixed_explicit_budgets_and_export(self):
        x=input_tensor('x',(17,19))
        kernel=Kernel('isolated_budgets',x*3+1)
        values={'x':np.arange(17*19,dtype='f4').reshape(17,19)}
        original=values['x'].copy()
        for backend in ('c','llvm'):
            choices=tuple(TuningConfig(Schedule(matrix_engine='sve',tile=(1,16,1),threads=n,
                task_policy='static'),backend) for n in (4,2))
            result=self.search(kernel,values,choices,**self.options(backend+'-explicit',kernel.interpret(**values)))
            self.assertEqual([r['status'] for r in result.report['candidates']],['measured']*2)
            self.assertEqual(result.report['context']['pool_cpus'],list(self.cpus))
            np.testing.assert_array_equal(values['x'],original)
            with NativePool(4,cpus=self.cpus,compiler=self.compiler) as pool:
                with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('AOT compiled')):
                    loaded=result.bundle.load(pool=pool)
                    np.testing.assert_array_equal(loaded(**values)[0],original*3+1)
            self.assertFalse(list(result.directory.glob('.worker-*')))

    def test_automatic_discovery_in_worker_and_compiler_free_replay(self):
        a,b=input_tensor('a',(17,23)),input_tensor('b',(23,19))
        kernel=Kernel('isolated_auto',a@b)
        rng=np.random.default_rng(981)
        values={'a':rng.normal(size=(17,23)).astype('f4'),'b':rng.normal(size=(23,19)).astype('f4')}
        before={k:v.copy() for k,v in values.items()}
        for backend in ('c','llvm'):
            options=self.options(backend+'-auto',kernel.interpret(**values))
            options['tuning'].update(backend=backend,max_candidates=8)
            result=self.search(kernel,values,**options)
            plan=result.report['context']['environment']['aks_schedule_discovery']
            self.assertEqual(plan['worker_discovery']['reduced_budgets'],[2])
            self.assertTrue(any(r['status']=='measured' and r['configuration']['schedule']['threads']==2
                                for r in result.report['candidates']))
            self.assertFalse(result.execution['caller_numa_placement_preserved'])
            for k,v in values.items(): np.testing.assert_array_equal(v,before[k])
            with NativePool(4,cpus=self.cpus,compiler=self.compiler) as pool:
                with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('AOT compiled')):
                    loaded=result.bundle.load(**({'pool':pool} if result.configuration.schedule.threads>1 else {}))
                    np.testing.assert_allclose(loaded(**values)[0],kernel.interpret(**values)[0],rtol=2e-4,atol=2e-5)

    def test_serial_stage_composition_mixed_budgets_export(self):
        from aks.composition import ExpressionPartition
        a,b,c=input_tensor('a',(17,23)),input_tensor('b',(23,19)),input_tensor('c',(19,11))
        kernel=Kernel('isolated_composition',(a@b)@c)
        rng=np.random.default_rng(314)
        values={n.attr('name'):rng.uniform(-.2,.2,n.shape).astype('f4') for n in kernel.inputs}
        base=TuningConfig(Schedule(matrix_engine='sme',threads=2), 'llvm',
            ExpressionPartition(Schedule(matrix_engine='sve',tile=(1,32,1)),_serial_stages=True))
        choices=(base,replace(base,schedule=replace(base.schedule,threads=4)))
        outputs=(np.full((17,11),-19,'f4'),)
        result=self.search(kernel,values,choices,outputs=outputs,
                            **self.options('mixed-composition',kernel.interpret(**values)))
        np.testing.assert_array_equal(outputs[0],-19)
        names=result.execution['bindings']
        bindings={names['inputs'][k]:v for k,v in values.items()}
        bindings.update(zip(names['outputs'],outputs))
        with NativePool(4,cpus=self.cpus,compiler=self.compiler) as pool:
            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('AOT compiled')):
                with result.bundle.prepare(bindings,pool=pool) as call: call()
        np.testing.assert_allclose(outputs[0],kernel.interpret(**values)[0],rtol=2e-4,atol=2e-5)


if __name__=='__main__': unittest.main()
