"""Whole-group isolation, frozen recovery and compiler-free deployment."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (Buffer, ConfirmationPolicy, GroupScheduleConfig, IsolatedTuningError,
                 IsolatedTuningTimeout, Kernel, KernelGroup, Schedule, input_tensor,
                 atomic_add, atomic_load, jit, tune_isolated)
from aks.isolated_recovery import search_contract, surviving_candidates
from aks.isolated_tuning import IsolatedTuningResult, _supervise
from aks.tuning_progress import observe
from test_auto_schedule import TARGET
from test_group_equivalence import native_fixture
from test_isolated_tuning import never_returns
import test_group_tuning


class IsolatedGroupTests(unittest.TestCase):
    def setUp(self):
        self.fixture = f = test_group_tuning.GroupTuningTests()
        f.setUp()
        self.addCleanup(f.doCleanups)

    def test_configuration_roundtrip_and_recovery_keep_original_frontier(self):
        configs = tuple(GroupScheduleConfig((Schedule(),)*2,'c',policy)
                        for policy in ('static','dynamic','ready','caller'))
        self.assertEqual(tuple(GroupScheduleConfig.from_dict(c.to_dict()) for c in configs), configs)
        for invalid in ({}, {'schedules':[],'backend':'c','policy':'ready','extra':0}):
            with self.assertRaises(ValueError): GroupScheduleConfig.from_dict(invalid)
        options=dict(max_candidates=3,policy=ConfirmationPolicy(2))
        contract=search_contract(configs,options,30)
        self.assertEqual(contract['kind'],'group')
        current,indices,recovered=surviving_candidates(contract,[0],options)
        self.assertEqual(current,configs[1:])
        self.assertEqual(indices,[1,2,3])
        self.assertEqual(recovered['max_candidates'],2)
        self.assertEqual(recovered['policy'].reference_index,1)
        with self.assertRaises(ValueError): surviving_candidates(contract,[2],options)

    def test_notifications_preserve_samples_and_reference_order(self):
        f, events = self.fixture, []
        with observe(events.append):
            result=f.search(policy=ConfirmationPolicy(1))
        self.assertEqual(result.report['candidates'][1]['samples_ns'],[100]*4)
        self.assertEqual({r['phase'] for r in events},
            {'preflight','preparation','initial-check','warmup','measurement','final-check'})
        self.assertEqual(events[0],dict(candidate=1,phase='preflight'))
        self.assertEqual(events[-1],dict(candidate=result.report['selected'],phase='final-check'))
        from aks import load_tuning_report
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'group.json'
            result.save(path)
            self.assertEqual(load_tuning_report(path),result.report)

    def test_existing_public_entry_builds_data_only_group_request(self):
        from aks.runtime import Toolchain
        f=self.fixture
        f.compiler.toolchain=Toolchain('not-executed-clang')
        observed=[]
        def request(record,tensors,directory):
            observed.append((record,tensors))
            return 'validated'
        options=dict(directory='unused',compiler=f.compiler,reference=f.refs,rtol=0,atol=0,
            environment={'scope':'offline-request'},target=TARGET,cpus=(0,1))
        with patch('aks.isolated_group.sys.platform','linux'), \
             patch('os.sched_getaffinity',return_value={0,1},create=True), \
             patch('aks.target.Target.host',return_value=TARGET), \
             patch('aks.isolated_tuning._run_request',side_effect=request):
            result=tune_isolated(f.group,f.inputs,f.configs,**options)
            self.assertEqual(result,'validated')
            tune_isolated(f.group,f.inputs,None,**options,tuning={'backend':'c','policies':('ready',)})
            for invalid in ({'pool':f.pool},{'workers':8},{'unknown':True}):
                with self.assertRaises(ValueError):
                    tune_isolated(f.group,f.inputs,f.configs,**options,tuning=invalid)
        self.assertEqual(observed[0][0]['kind'],'group')
        self.assertEqual(tuple(observed[0][0]['cpus']),(0,1))
        self.assertIs(observed[0][1]['inputs'],f.inputs)
        self.assertIsNone(observed[1][0]['configurations'])
        self.assertEqual(observed[1][0]['tuning']['backend'],'c')


def install_group_clock():
    from itertools import count
    patch('aks.group_tuning.time.perf_counter_ns',side_effect=count(1,1000)).start()


def increment_buffer(state: Buffer):
    atomic_add(state,0,1)
    return atomic_load(state,0)


class _NativeGroupBase(unittest.TestCase):
    def setUp(self):
        from aks.runtime import Compiler
        self.root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'isolated-group'
        self.root.mkdir(parents=True,exist_ok=True)
        self.compiler=Compiler(cache_dir=self.root/'caller-cache')
        self.cpus=tuple(sorted(os.sched_getaffinity(0))[:2])

    def options(self,name,reference):
        return dict(directory=self.root/name,compiler=self.compiler,reference=reference,
            cpus=self.cpus,rtol=1e-5,atol=1e-5,max_seconds=100,
            environment={'scope':'isolated-group-correctness'},
            tuning={'objective':'checked','rounds':2,'repetitions':3,'warmups':0})

    def search(self,*args,stall=None,**kwargs):
        def supervise(command,seconds,log,**options):
            command=list(command)
            setup=(f'sys.path.insert(0,{str(Path(__file__).parent)!r}); '
                   'from test_isolated_group import install_group_clock; install_group_clock(); ')
            if stall is not None:
                setup+=('from test_isolated_recovery import install_worker_probe; '
                        f'install_worker_probe({stall[0]!r},{stall[1]!r}); ')
            command[3]=command[3].replace('_worker()',setup+'_worker()')
            return _supervise(command,seconds,log,**options)
        with patch('aks.isolated_tuning._supervise',side_effect=supervise):
            return tune_isolated(*args,**kwargs)

    def check_result(self,result):
        self.assertEqual(result.execution['bundle_kind'],'program')
        self.assertFalse(result.execution['caller_numa_placement_preserved'])
        self.assertFalse(list(result.directory.glob('.worker-*')))
        self.assertEqual(IsolatedTuningResult(result.directory).configuration,result.configuration)

    def replay(self,result,inputs,outputs):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        names=result.execution['bindings']
        bindings={names['inputs'][i][name]:a for i,row in enumerate(inputs) for name,a in row.items()}
        bindings.update({name:a for names,row in zip(names['outputs'],outputs) for name,a in zip(names,row)})
        with NativePool(len(self.cpus),cpus=self.cpus,compiler=self.compiler) as pool:
            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('AOT compiled')):
                with result.bundle.prepare(bindings,pool=pool) as loaded:
                    loaded()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm group isolation required')
class NativeIsolatedGroupTests(_NativeGroupBase):
    def test_modified_input_references_and_effect_dependencies(self):
        for backend in ('c','llvm'):
            state=np.array([7],dtype='i4')
            fn=jit(increment_buffer)
            bound,arrays,_=fn._bind((state,),{})
            kernel,_=fn._trace_bound(bound)
            name=next(n.attr('name') for n in kernel.inputs if n.op=='buffer_input')
            group=KernelGroup('effect_pair',(kernel,kernel))
            inputs=(arrays,arrays)
            refs={n:((np.array(7+2*n-1,'i4'),),(np.array(7+2*n,'i4'),)) for n in (1,3)}
            modified={n:({name:np.array([7+2*n],'i4')},{name:np.array([7+2*n],'i4')}) for n in (1,3)}
            outputs=((np.array(-9,'i4'),),(np.array(-11,'i4'),))
            configs=(GroupScheduleConfig((Schedule(),)*2,backend,'ready'),)
            result=self.search(group,inputs,configs,outputs=outputs,input_reference=modified,
                               **self.options('effects-'+backend,refs))
            self.check_result(result)
            self.assertEqual(result.report['context']['dependency_plan']['stages'],[[0],[1]])
            np.testing.assert_array_equal(state,[7])
            self.assertEqual(outputs[0][0],-9)
            self.assertEqual(outputs[1][0],-11)
            self.replay(result,inputs,outputs)
            np.testing.assert_array_equal(state,[9])
            self.assertEqual(outputs[0][0],8)
            self.assertEqual(outputs[1][0],9)

    def test_explicit_equivalence_mixed_types_strides_and_inplace_aot(self):
        for backend in ('c','llvm'):
            for threads in (1,2):
                group,configs,inputs,outputs,refs=native_fixture(backend,threads,True)
                initial=inputs[0]['x'].copy()
                options=self.options(f'explicit-{backend}-{threads}',refs)
                options['tuning']['policy']=ConfirmationPolicy(1)
                result=self.search(group,inputs,configs,outputs=outputs,**options)
                self.check_result(result)
                self.assertEqual([r['status'] for r in result.report['candidates']],['binary-equivalent','measured'])
                self.assertEqual(result.report['selected'],1)
                np.testing.assert_array_equal(inputs[0]['x'],initial)
                np.testing.assert_array_equal(outputs[1][0],-99)
                inputs[0]['x'][...] += 7
                self.replay(result,inputs,outputs)
                np.testing.assert_array_equal(outputs[0][0],initial+8)
                np.testing.assert_array_equal(outputs[1][0],refs[1][1][0])

    def test_automatic_discovery_dependent_aliases_and_empty_groups(self):
        x=input_tensor('x',('N',))
        group=KernelGroup('dependent',(Kernel('a',x+1),Kernel('b',x*3)))
        for backend in ('c','llvm'):
            original=np.arange(7,dtype='f4')
            intermediate=np.full(7,-19,'f4')
            inputs=(dict(x=original),dict(x=intermediate))
            outputs=((intermediate,),(original,))
            first=(original+1)*3
            second=(first+1)*3
            refs={1:((original+1,),(first,)),3:((second+1,),((second+1)*3,))}
            initial=original.copy()
            options=self.options('auto-'+backend,refs)
            options['tuning'].update(backend=backend,max_candidates=4)
            result=self.search(group,inputs,None,outputs=outputs,**options)
            self.check_result(result)
            self.assertIn('aks_group_schedule_discovery',result.report['context']['environment'])
            self.assertEqual(result.report['context']['dependency_plan']['stages'],[[0],[1]])
            np.testing.assert_array_equal(original,initial)
            np.testing.assert_array_equal(intermediate,-19)
            self.replay(result,inputs,outputs)
            np.testing.assert_array_equal(original,first)
        options=self.options('empty',())
        result=self.search(KernelGroup('empty',()),(),(GroupScheduleConfig((),'c','ready'),),**options)
        self.check_result(result)
        self.replay(result,(),())


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm recovery required')
class NativeIsolatedGroupRecoveryTests(_NativeGroupBase):
    def fixture(self):
        x=input_tensor('x',(7,))
        group=KernelGroup('increment',(Kernel('step',x+1),))
        value=np.arange(7,dtype='f4')
        configs=tuple(GroupScheduleConfig((Schedule(),),'c',policy)
                      for policy in ('static','dynamic','ready','caller'))
        return group,(dict(x=value),),configs,((value+1,),)

    def test_candidate_timeout_keeps_frontier_and_reference(self):
        group,inputs,configs,refs=self.fixture()
        options=self.options('recovered',refs)
        options['max_seconds']=36
        options['tuning'].update(max_candidates=3,policy=ConfirmationPolicy(2))
        result=self.search(group,inputs,configs,stall=(0,'initial-check'),**options)
        self.check_result(result)
        self.assertEqual(result.execution['original_indices'],[1,2,3])
        self.assertEqual([r['candidate'] for r in result.execution['recovery']],[0])
        self.assertEqual(result.report['selection_policy']['reference_index'],1)
        self.assertEqual(result.report['candidates'][2]['status'],'budget-skipped')
        np.testing.assert_array_equal(inputs[0]['x'],np.arange(7))
        outputs=((np.zeros(7,'f4'),),)
        self.replay(result,inputs,outputs)
        np.testing.assert_array_equal(outputs[0][0],refs[0][0])
        options=self.options('protected',refs)
        options['max_seconds']=16
        options['tuning']['policy']=ConfirmationPolicy(1)
        with self.assertRaises(IsolatedTuningTimeout) as caught:
            self.search(group,inputs,configs[:2],stall=(1,'initial-check'),**options)
        self.assertEqual(caught.exception.report['progress']['candidate'],1)
        self.assertEqual(caught.exception.report['recovery'],[])
        self.assertFalse((self.root/'protected/bundle').exists())

    def test_automatic_recovery_reuses_frozen_discovery(self):
        group,inputs,_,refs=self.fixture()
        options=self.options('auto-recovered',refs)
        options['max_seconds']=36
        options['tuning'].update(backend='c',max_candidates=3)
        result=self.search(group,inputs,None,stall=(1,'preflight'),**options)
        self.check_result(result)
        self.assertEqual([r['candidate'] for r in result.execution['recovery']],[1])
        self.assertEqual(result.execution['original_indices'],[0,2])
        plan=result.report['context']['environment']['aks_group_schedule_discovery']
        eligible=[r['configuration'] for r in plan['candidates'] if r['status']=='eligible']
        for row,index in zip(result.report['candidates'],result.execution['original_indices']):
            self.assertEqual(row['configuration'],eligible[index])

    def test_true_infinite_group_and_wrong_references_publish_nothing(self):
        buffer,limit=np.array([0,0],dtype='i4'),np.array(1,dtype='i4')
        fn=jit(never_returns)
        bound,arrays,_=fn._bind((buffer,limit),{})
        kernel,_=fn._trace_bound(bound)
        modified=next(n.attr('name') for n in kernel.inputs if n.op=='buffer_input')
        refs={n:((np.array(0,'i4'),),) for n in (1,3)}
        input_refs={n:({modified:buffer.copy()},) for n in (1,3)}
        output=np.array(-19,'i4')
        options=self.options('infinite',refs)
        options['max_seconds']=45
        before=sorted(str(p) for p in self.compiler.cache.rglob('*'))
        with self.assertRaises(IsolatedTuningTimeout) as caught:
            self.search(KernelGroup('infinite',(kernel,)),(arrays,),
                (GroupScheduleConfig((Schedule(),),'c','ready'),),outputs=((output,),),input_reference=input_refs,**options)
        self.assertEqual(caught.exception.report['progress']['phase'],'initial-check')
        np.testing.assert_array_equal(buffer,[0,0])
        self.assertEqual(output,-19)
        self.assertEqual(before,sorted(str(p) for p in self.compiler.cache.rglob('*')))
        group,inputs,configs,refs=self.fixture()
        options=self.options('wrong',((np.zeros(7,'f4'),),))
        with self.assertRaises(IsolatedTuningError) as wrong:
            self.search(group,inputs,configs[:1],**options)
        self.assertIn('AssertionError',wrong.exception.report['error'])
        for name in ('infinite','wrong','protected'):
            self.assertFalse((self.root/name/'bundle').exists())
            self.assertFalse(list((self.root/name).glob('.worker-*')))


if __name__=='__main__': unittest.main()
