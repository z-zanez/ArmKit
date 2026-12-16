"""Static single-stream teams preserve arithmetic, controls and explicit schedules."""
from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, input_tensor, jit, load_function
from aks.auto_schedule import _default_pointwise_parallel, _full_budget_pointwise_parallel
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.testing import guarded_empty
from test_auto_schedule import TARGET, offline_compiler


def affine(x, a):
    return (x+a)*.5-x*.125


def multiply(x, a):
    return x*a


class SingleStreamPolicyTests(unittest.TestCase):
    def choose(self,kernel,workers=32,target=TARGET,backend='llvm'):
        s=Schedule(matrix_engine='sve',tile=(1,target.sve_bits//32,1))
        kw=dict(compiler=offline_compiler(),target=target,backend=backend,workers=workers)
        return _default_pointwise_parallel(kernel,s,**kw), s, kw

    def test_work_boundaries_and_awkward_shapes(self):
        for backend in ('llvm','c'):
            for n,threads in ((127,1),(262143,1),(262144,8),(262161,8),
                              (393233,8),(524288,16),(786449,16),(1048576,32)):
                x=input_tensor('x',(n,)); a=input_tensor('a',())
                selected,_,_=self.choose(Kernel('single',x*a),backend=backend)
                self.assertEqual(selected.threads,threads)
                self.assertEqual(selected.math_mode,'strict')

    def test_existing_full_teams_and_other_families(self):
        for shape in ((262144,),(524288,),(1048576,),(257,2049)):
            x=input_tensor('x',shape); y=input_tensor('y',shape)
            for expr in (x,x+y,x.sqrt(),x.exp(),x.sum()):
                for workers in (2,3,7,16,32):
                    k=Kernel('unchanged',expr)
                    selected,s,kw=self.choose(k,workers)
                    self.assertEqual(selected,_full_budget_pointwise_parallel(k,s,**kw))

    def test_vector_width_and_worker_budgets(self):
        for bits in (128,256,512,1024,2048):
            target=replace(TARGET,sve_bits=bits,sme_bits=bits)
            for shape in ((262143,),(262161,),(786449,),(257,2049)):
                x=input_tensor('x',shape); k=Kernel('single',x*x+.25)
                for workers in (1,2,3,7,16,31,32):
                    selected,s,kw=self.choose(k,workers,target)
                    self.assertGreaterEqual(selected.threads,1)
                    self.assertLessEqual(selected.threads,workers)
                    old=s if workers==1 else _full_budget_pointwise_parallel(k,s,**kw)
                    if old.threads>1: self.assertEqual(selected,old)
                    if selected!=old:
                        self.assertEqual(selected.threads & (selected.threads-1),0)
                        self.assertEqual(selected.tile,old.tile)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','requires LX2 allocation')
class SingleStreamNativeTests(unittest.TestCase):
    def test_layouts_special_values_aliases_and_reload(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'single-stream'
        compiler=Compiler(cache_dir=root/'cache')
        with NativePool(32,compiler=compiler) as pool, ExitStack() as forbidden:
            for name in ('aks.auto_schedule.tune','aks.auto_schedule.tune_cached',
                         'aks.source_tuning.tune_source','aks.native_timing.NativeTimer.measure'):
                forbidden.enter_context(patch(name,side_effect=AssertionError('profiling forbidden')))
            for backend in ('llvm','c'):
                for fn in (affine,multiply):
                    original=np.linspace(-2,2,262161,dtype='f4')
                    original[:8]=(0.,-0.,np.inf,-np.inf,np.nan,np.finfo('f4').tiny,
                                  np.nextafter(np.float32(0),np.float32(1)),1.)
                    alpha=np.array(-.5,'f4')
                    for mode in ('C','reverse','stride2','broadcast'):
                        x=(original.copy() if mode=='C' else original[::-1] if mode=='reverse'
                           else np.repeat(original,2)[::2] if mode=='stride2'
                           else np.broadcast_to(original[7:8],original.shape))
                        with patch('aks.auto_schedule._default_pointwise_parallel',_full_budget_pointwise_parallel):
                            with jit(fn,compiler=compiler,backend=backend,pool=pool) as baseline:
                                expected=baseline(x,alpha).copy()
                        with jit(fn,compiler=compiler,backend=backend,pool=pool) as entry:
                            compiled=entry.compile(x,alpha)
                            self.assertEqual(compiled.stage_schedules[0].threads,8)
                            out=guarded_empty(x.shape,'f4')
                            scratch=guarded_empty((compiled.workspace_bytes,),'u1')
                            with compiled.prepare(x,alpha,outputs=out.array,workspace=scratch.array) as call:
                                call()
                                np.testing.assert_array_equal(out.array.view('u4'),expected.view('u4'))
                                out.check(); scratch.check()
                                location=call.export(root/f'{backend}-{fn.__name__}-{mode}')
                            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                                with load_function(location,pool=pool) as loaded:
                                    np.testing.assert_array_equal(loaded(x,alpha).view('u4'),expected.view('u4'))
                            if mode=='C':
                                saved=x.copy()
                                with compiled.prepare(x,alpha,outputs=x) as call:
                                    call()
                                np.testing.assert_array_equal(x.view('u4'),expected.view('u4'))
                                x[...] = saved

    def test_explicit_serial_schedule_is_not_overridden(self):
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'single-stream-explicit')
        x=np.full(262161,.5,'f4'); a=np.array(.25,'f4')
        explicit=Schedule(matrix_engine='sve',tile=(1,16,1))
        with NativePool(32,compiler=compiler) as pool:
            with patch('aks.auto_schedule._default_pointwise_parallel',side_effect=AssertionError('explicit overridden')):
                for backend in ('llvm','c'):
                    with jit(multiply,compiler=compiler,backend=backend,pool=pool,schedule=explicit) as fn:
                        self.assertEqual(fn.compile(x,a).stage_schedules[0],explicit)
                        np.testing.assert_array_equal(fn(x,a),x*a)


if __name__=='__main__':
    unittest.main()
