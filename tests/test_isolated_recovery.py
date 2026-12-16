"""A stuck candidate must not consume the whole isolated search."""
from dataclasses import replace
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import ConfirmationPolicy, Kernel, Schedule, TuningConfig, input_tensor, tune_isolated
from aks.isolated_recovery import CandidateTimeout, can_continue, search_contract, surviving_candidates
from aks.isolated_tuning import IsolatedTuningResult, IsolatedTuningTimeout, _supervise


class IsolatedRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.configs=tuple(TuningConfig(Schedule(tile=(1,n,1)),'c') for n in (4,8,16,32))

    def test_budget_priority_reference_and_original_indices(self):
        options=dict(max_candidates=3,search_order=[2,0,3,1],policy=ConfirmationPolicy(3))
        contract=search_contract(self.configs,options,120)
        self.assertEqual(contract['allowed'],[0,2,3])
        self.assertEqual(contract['phase_seconds'],40)
        configs,indices,current=surviving_candidates(contract,[0],options)
        self.assertEqual(indices,[1,2,3])
        self.assertEqual(configs,self.configs[1:])
        self.assertEqual(current['search_order'],[2,1,0])
        self.assertEqual(current['max_candidates'],2)
        self.assertEqual(current['policy'].reference_index,2)
        self.assertEqual(options['policy'].reference_index,3)
        self.assertTrue(can_continue(contract,[],dict(candidate=0)))
        for index in (True,1,3,None,-1,99):
            self.assertFalse(can_continue(contract,[],dict(candidate=index)))
        for excluded in ([1],[3]):
            with self.assertRaises(ValueError): surviving_candidates(contract,excluded,options)

    def test_no_recovery_does_not_change_original_options(self):
        for count in (1,2,4):
            contract=search_contract(self.configs[:count],{},80)
            configs,indices,options=surviving_candidates(contract,[],{})
            self.assertEqual(configs,self.configs[:count])
            self.assertEqual(indices,list(range(count)))
            self.assertEqual(options,{})
            self.assertEqual(contract['phase_seconds'],80/count)
        one=search_contract(self.configs[:1],{},80)
        self.assertFalse(can_continue(one,[],dict(candidate=0)))
        with self.assertRaises(ValueError): surviving_candidates(one,[0],{})


def install_worker_probe(candidate,phase):
    """Test-only native blocking call; no product injection option is added."""
    import aks.isolated_tuning as isolated
    original=isolated._write
    def write(path,data):
        original(path,data)
        if Path(path).name=='progress.json' and data.get('candidate')==candidate and data.get('phase')==phase:
            ctypes.CDLL(None).pause()
            raise RuntimeError('injected native pause returned unexpectedly')
    isolated._write=write
    # These runs establish recovery correctness, not another throughput sweep.
    from itertools import count
    patch('aks.tuning.time.perf_counter_ns',side_effect=count(1,1000)).start()


@unittest.skipUnless(sys.platform=='linux','Linux process-group supervision required')
class RecoverySupervisorTests(unittest.TestCase):
    def test_phase_timeout_and_global_deadline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            script=('import json,sys,time; from pathlib import Path; '
                'Path(sys.argv[1]).write_text(json.dumps(dict(candidate=2,phase="initial-check",phase_seconds=.2))); '
                'time.sleep(10)')
            with self.assertRaises(CandidateTimeout) as caught:
                _supervise([sys.executable,'-I','-c',script,str(root/'progress')],3,root/'candidate.log',progress=root/'progress')
            self.assertEqual(caught.exception.progress['candidate'],2)
            with self.assertRaises(subprocess.TimeoutExpired) as caught:
                _supervise([sys.executable,'-I','-c','import time; time.sleep(10)'],.2,root/'total.log')
            self.assertNotIsInstance(caught.exception,CandidateTimeout)

    def test_progress_resets_phase_but_never_total_deadline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            script=('import json,sys,time,os; from pathlib import Path\n'
                'p=Path(sys.argv[1])\n'
                'for i in range(100):\n'
                ' q=p.with_suffix(".tmp"); q.write_text(json.dumps(dict(candidate=1,phase="measurement",sequence=i,phase_seconds=.3))); os.replace(q,p); time.sleep(.08)\n')
            with self.assertRaises(subprocess.TimeoutExpired) as caught:
                _supervise([sys.executable,'-I','-c',script,str(root/'progress')],.7,root/'progress.log',progress=root/'progress')
            self.assertNotIsInstance(caught.exception,CandidateTimeout)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm job required')
class NativeIsolatedRecoveryTests(unittest.TestCase):
    def setUp(self):
        from aks.runtime import Compiler
        self.root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'isolated-recovery'
        self.root.mkdir(parents=True,exist_ok=True)
        self.compiler=Compiler(cache_dir=self.root/'caller-cache')

    def search(self,*args,candidate=0,phase='initial-check',**kwargs):
        def supervise(command,seconds,log,**options):
            command=list(command)
            command[3]=command[3].replace('_worker()',
                f'sys.path.insert(0,{str(Path(__file__).parent)!r}); '
                f'from test_isolated_recovery import install_worker_probe; install_worker_probe({candidate!r},{phase!r}); _worker()')
            return _supervise(command,seconds,log,**options)
        with patch('aks.isolated_tuning._supervise',side_effect=supervise):
            return tune_isolated(*args,**kwargs)

    def options(self,name,reference):
        return dict(directory=self.root/name,compiler=self.compiler,reference=reference,
            rtol=1e-5,atol=1e-5,environment={'scope':'recovery-correctness-only'},max_seconds=24,
            tuning=dict(rounds=2,repetitions=1,warmups=0,policy=None))

    def test_native_stall_recovers_both_backends_and_keeps_caller_data(self):
        from aks.runtime import Compiler
        x=input_tensor('x',(17,19))
        kernel=Kernel('isolated_recovery',x*2+1)
        values={'x':np.arange(323,dtype='f4').reshape(17,19)}
        for backend,phase in (('c','initial-check'),('llvm','measurement')):
            outputs=(np.full((17,19),-19,'f4'),)
            choices=tuple(TuningConfig(Schedule(matrix_engine='sve',tile=(1,n,1)),backend) for n in (16,32,64))
            result=self.search(kernel,values,choices,phase=phase,outputs=outputs,
                **self.options(backend,kernel.interpret(**values)))
            self.assertEqual(result.execution['original_indices'],[1,2])
            self.assertEqual([r['candidate'] for r in result.execution['recovery']],[0])
            self.assertEqual(result.execution['recovery'][0]['phase'],phase)
            self.assertEqual(result.report['rounds_completed'],2)
            self.assertNotIn(result.configuration,(choices[0],))
            np.testing.assert_array_equal(outputs[0],-19)
            np.testing.assert_array_equal(values['x'],np.arange(323,dtype='f4').reshape(17,19))
            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                np.testing.assert_array_equal(result.bundle.load()(**values)[0],values['x']*2+1)
            self.assertFalse(list(result.directory.glob('.worker-*')))
            self.assertTrue((result.directory/'worker-1.log').is_file())
            self.assertEqual(IsolatedTuningResult(result.directory).configuration,result.configuration)

    def test_confirmation_reference_timeout_still_aborts(self):
        x=input_tensor('x',(7,))
        values={'x':np.arange(7,dtype='f4')}
        choices=tuple(TuningConfig(Schedule(matrix_engine='sve',tile=(1,n,1)),'c') for n in (16,32))
        options=self.options('protected',(values['x']+1,))
        options['tuning']['policy']=ConfirmationPolicy(0)
        options['max_seconds']=12
        with self.assertRaises(IsolatedTuningTimeout) as caught:
            self.search(Kernel('protected',x+1),values,choices,**options)
        self.assertEqual(caught.exception.report['progress']['candidate'],0)
        self.assertEqual(caught.exception.report['recovery'],[])
        self.assertFalse((self.root/'protected/bundle').exists())
        self.assertFalse(list((self.root/'protected').glob('.worker-*')))

    def test_automatic_composition_freezes_discovery_and_exports(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        a,b=input_tensor('a',(9,5)),input_tensor('b',(5,7))
        kernel=Kernel('auto_recovery',(a@b)*2+1)
        values={'a':np.arange(45,dtype='f4').reshape(9,5),'b':np.ones((5,7),'f4')}
        options=self.options('auto-composition',kernel.interpret(**values))
        options['max_seconds']=80
        options['cpus']=tuple(sorted(os.sched_getaffinity(0))[:2])
        options['tuning'].update(backend='c',max_candidates=4)
        result=self.search(kernel,values,candidate=1,phase='preflight',**options)
        self.assertEqual([r['candidate'] for r in result.execution['recovery']],[1])
        original=result.execution['original_indices']
        self.assertNotIn(1,original)
        self.assertEqual(result.report['max_candidates'],3)
        self.assertIn('aks_schedule_discovery',result.report['context']['environment'])
        self.assertTrue(all(original[r['index']]<4 for r in result.report['candidates'] if r['status']=='measured'))
        with NativePool(2,cpus=options['cpus'],compiler=self.compiler) as pool:
            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                if result.execution['bundle_kind']=='operator':
                    loaded=result.bundle.load(**({'pool':pool} if result.configuration.schedule.threads>1 else {}))
                    actual=loaded(**values)[0]
                else:
                    names=result.execution['bindings']
                    actual=np.empty((9,7),'f4')
                    bindings={names['inputs'][k]:v for k,v in values.items()}
                    bindings[names['outputs'][0]]=actual
                    with result.bundle.prepare(bindings,pool=pool) as loaded: loaded()
                np.testing.assert_allclose(actual,kernel.interpret(**values)[0],rtol=1e-5,atol=1e-5)


if __name__=='__main__': unittest.main()
