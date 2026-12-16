from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, input_tensor, jit, load_function
from aks.bundle import OperatorBundle, export_bundle
from aks.default_plan_choice import default_choice_plan
from aks.plan_choice import ChoiceExecutable, StrideChoice
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.testing import guarded_empty
from test_auto_schedule import TARGET, offline_compiler


def root(x): return x.sqrt()
def quotient(x,y): return x/(abs(y)+1)
def affine_root(x,y): return x.sqrt()*.75+y
def affine_div(x,y): return (x+.5*y)/(abs(y)+1)


def execution_contract(directory):
    data=OperatorBundle(directory).manifest
    result={k:v for k,v in data.items() if k not in ('libraries','children','files')}
    result['kernel']=Kernel.from_json(json.dumps(data['kernel'])).to_dict(include_sources=False)
    result['children']=[]
    for key in data['children']:
        library=data['libraries'][key]
        metadata=dict(library['artifact']['metadata'])
        metadata.pop('source_sha256',None)
        result['children'].append(dict(sha256=data['files'][library['library']],metadata=metadata))
    result['support']={name:sha for name,sha in data['files'].items() if not name.startswith('kernels/')}
    return result


class PointwiseChoicePolicyTests(unittest.TestCase):
    def test_classes_guards_and_unknown_hardware(self):
        compiler=offline_compiler()
        base=Schedule(matrix_engine='sve',tile=(1,16,1),threads=32,task_rows=16384,task_policy='static')
        x=input_tensor('x',(524288,))
        y=input_tensor('y',x.shape)
        def plan(out,previous=base,target=TARGET):
            return default_choice_plan(Kernel('pointwise',out),previous,compiler=compiler,target=target,backend='llvm')
        with patch('aks.cache_locality.private_l2_bytes',return_value=768*1024), \
                patch.object(compiler,'inspect',return_value=SimpleNamespace(workspace_bytes=0)):
            for out in (root(x),quotient(x,y),affine_root(x,y),affine_div(x,y)):
                selector,selected=plan(out)
                self.assertLess(selected.threads,32)
                self.assertEqual(selector.select((1,)*selector.stride_count),0)
                for slot in range(selector.stride_count):
                    for stride in (-1,2):
                        strides=[1]*selector.stride_count
                        strides[slot]=stride
                        self.assertEqual(selector.select(strides),1)
            for out in (1/x.sqrt(),x+y,x.sqrt()/(abs(y)+1)):
                self.assertIsNone(plan(out))
            self.assertIsNone(plan(root(x),replace(base,threads=16)))
            self.assertIsNone(plan(root(x),target=replace(TARGET,sve_bits=256)))
            self.assertIsNone(plan(root(input_tensor('wide',(512,1024)))))
            self.assertIsNone(plan(root(x)+input_tensor('scalar',())))
            many=x.sqrt()
            for _ in range(9): many=many+y
            self.assertIsNone(plan(many))
        for cache in (None,0,512*1024,1024*1024):
            with patch('aks.cache_locality.private_l2_bytes',return_value=cache):
                self.assertIsNone(plan(root(x)))

    def test_legality_and_fail_closed(self):
        compiler=offline_compiler()
        x=input_tensor('x',(524288,))
        kernel=Kernel('pointwise',x.sqrt())
        base=Schedule(matrix_engine='sve',tile=(1,16,1),threads=32,task_rows=16384,task_policy='static')
        with patch('aks.cache_locality.private_l2_bytes',return_value=768*1024):
            for failure in (ValueError('unsupported'),NotImplementedError('unsupported')):
                with patch.object(compiler,'inspect',side_effect=failure):
                    self.assertIsNone(default_choice_plan(kernel,base,compiler=compiler,target=TARGET,backend='c'))
            with patch.object(compiler,'inspect',return_value=SimpleNamespace(workspace_bytes=1<<31)):
                self.assertIsNone(default_choice_plan(kernel,base,compiler=compiler,target=TARGET,backend='c'))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','requires LX2 job')
class PointwiseChoiceNativeTests(unittest.TestCase):
    def test_identity_fallback_reload_and_graph(self):
        artifact=Path(os.environ['AKS_TEST_ARTIFACTS'])/'pointwise-choice'
        compiler=Compiler(cache_dir=artifact/'cache')
        with NativePool(32,compiler=compiler) as pool, ExitStack() as forbidden:
            for name in ('aks.auto_schedule.tune','aks.auto_schedule.tune_cached',
                         'aks.source_tuning.tune_source','aks.tuning.tune','aks.native_timing.NativeTimer.measure'):
                forbidden.enter_context(patch(name,side_effect=AssertionError('profiling forbidden')))
            for backend in ('llvm','c'):
                for function in (root,quotient,affine_root,affine_div):
                    x=np.linspace(.25,16,524289,dtype='f4')
                    y=np.full(x.shape,.5,'f4')
                    x[:6]=(0.,-0.,np.inf,np.nan,-1.,np.finfo('f4').tiny)
                    args=(x,) if function is root else (x,y)
                    case=artifact/f'{backend}-{function.__name__}'
                    with patch('aks.default_plan_choice._pointwise_plan',return_value=None):
                        with jit(function,compiler=compiler,backend=backend,pool=pool) as old:
                            old_compiled=old.compile(*args)
                            fallback_schedule=old_compiled.executable.schedule
                            expected=old(*args).copy()
                            export_bundle(old_compiled.executable,case/'fallback')
                        workers=8 if function is root else 16
                        rows=((x.size+workers-1)//workers+15)//16*16
                        direct_schedule=replace(fallback_schedule,threads=workers,task_rows=rows)
                        with jit(function,compiler=compiler,backend=backend,pool=pool,schedule=direct_schedule) as direct:
                            export_bundle(direct.compile(*args).executable,case/'measured-candidate')
                    with jit(function,compiler=compiler,backend=backend,pool=pool) as fn:
                        compiled=fn.compile(*args)
                        choice=compiled.executable
                        self.assertIs(type(choice),ChoiceExecutable)
                        for index,name in ((0,'measured-candidate'),(1,'fallback')):
                            export_bundle(choice.branches[index],case/f'branch-{index}')
                            self.assertEqual(execution_contract(case/f'branch-{index}'),execution_contract(case/name))
                        output=guarded_empty(x.shape,'f4')
                        workspace=guarded_empty((compiled.workspace_bytes,),'u1')
                        for mode in ('C','reverse','slice'):
                            a=x.copy() if mode=='C' else x[::-1].copy()[::-1] if mode=='reverse' else np.repeat(x,2)[::2]
                            actual_args=(a,) if function is root else (a,y)
                            with compiled.prepare(*actual_args,outputs=output.array,workspace=workspace.array) as call:
                                self.assertIs(call.native_call.executable,choice.branches[0 if mode=='C' else 1])
                                with patch.object(StrideChoice,'select',side_effect=AssertionError('replay selected')):
                                    call()
                                np.testing.assert_array_equal(output.array,expected)
                                output.check(); workspace.check()
                        bundle=compiled.export(case/'function')
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                            with load_function(bundle,pool=pool) as loaded:
                                for a in (x,x[::-1].copy()[::-1]):
                                    np.testing.assert_array_equal(loaded(*((a,) if function is root else (a,y))),expected)
                        with compiled.prepare(*args) as prepared:
                            graph=pool.prepare_sequence((prepared.native_call,))
                            self.assertIs(graph.calls[0].executable,choice.branches[-1])
                            graph()
                            np.testing.assert_array_equal(prepared.native_call.outputs[0],expected)
                        with patch('aks.default_plan_choice.with_default_choice',side_effect=AssertionError('explicit overridden')):
                            with jit(function,compiler=compiler,backend=backend,pool=pool,schedule=choice.schedule) as explicit:
                                self.assertNotIsInstance(explicit.compile(*args).executable,ChoiceExecutable)
