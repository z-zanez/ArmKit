from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, bfloat16_dtype, input_tensor, jit, load_function
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.default_plan_choice import default_choice_plan
from aks.plan_choice import ChoiceExecutable, StrideChoice
from aks.pool import NativePool
from aks.preparation import validate_preparations
from aks.runtime import Compiler
from aks.testing import guarded_empty
from test_auto_schedule import TARGET, offline_compiler
from test_sme_widened_operand import ordered_reference


def matmul(a, b): return a @ b


class BF16ChoicePolicyTests(unittest.TestCase):
    def test_class_and_layout_guards(self):
        compiler = offline_compiler()
        base = Schedule(matrix_engine='sme', threads=32, tile=(32,32,32),
                        task_shape=(64,128), shared_packing=True, task_policy='static')
        with patch('aks.cache_locality.private_l2_bytes', return_value=768*1024), \
                patch.object(compiler, 'inspect', return_value=SimpleNamespace(workspace_bytes=1024)):
            for m,n,k in ((257,511,129),(384,640,193),(512,512,512),(769,1025,257)):
                a, b = input_tensor('a',(m,k),'bf16'), input_tensor('b',(k,n),'bf16')
                graph = Kernel('compact', a @ b)
                selector, chosen = default_choice_plan(graph,base,compiler=compiler,target=TARGET,backend='llvm')
                self.assertTrue(chosen._compact_bf16_rhs)
                self.assertEqual(replace(chosen,_compact_bf16_rhs=False),base)
                self.assertIsNone(default_choice_plan(graph,base,compiler=compiler,
                    target=replace(TARGET,sme_bits=256),backend='llvm'))
                self.assertEqual(selector.select((k,1,n,1)),0)
                self.assertEqual(selector.select((k,1,n,-1)),1)
                for strides in ((1,m,n,1),(k,1,1,k),(-k,-1,n,1),(k,1,2*n,2)):
                    self.assertEqual(selector.select(strides),2)
                for other in (replace(base,threads=16),replace(base,shared_packing=False),
                              replace(base,math_mode='fast'),replace(base,_compact_bf16_rhs=True)):
                    self.assertIsNone(default_choice_plan(graph,other,compiler=compiler,target=TARGET,backend='c'))
                for output in (a @ b + 1,a @ (b+b)):
                    self.assertIsNone(default_choice_plan(Kernel('other',output),base,
                        compiler=compiler,target=TARGET,backend='c'))
        for cache in (None,0,512*1024):
            with patch('aks.cache_locality.private_l2_bytes', return_value=cache):
                self.assertIsNone(default_choice_plan(graph,base,compiler=compiler,target=TARGET,backend='c'))

    def test_lowering_storage_and_unchanged_default(self):
        a,b = input_tensor('a',(33,31),'bf16'),input_tensor('b',(31,65),'bf16')
        graph = Kernel('narrow',a @ b)
        base = Schedule(matrix_engine='sme',tile=(32,32,32),pack_rhs=True)
        self.assertNotIn('_compact_bf16_rhs',base.to_dict())
        chosen = replace(base,_compact_bf16_rhs=True)
        self.assertEqual(Schedule(**chosen.to_dict()),chosen)
        wide,narrow = lower_sme(graph,base,TARGET),lower_sme(graph,chosen,TARGET)
        self.assertLess(narrow.workspace_bytes,wide.workspace_bytes)
        validate_preparations(narrow)
        regions = [p for p in narrow.preparations if dict(p.layout).get('storage')=='bf16']
        self.assertEqual(len(regions),1)
        self.assertEqual(regions[0].operand.args[0].attr('name'),'b')
        for emitter in (ArmCEmitter,ArmLLVMEmitter):
            source = emitter().emit(narrow)
            self.assertNotIn('bfmopa',source)
            self.assertNotEqual(emitter().emit(wide),source)
        for kwargs in (dict(math_mode='fast'),dict(matrix_engine='sve'),dict(bf16_mode='sme-standard')):
            with self.assertRaises(ValueError): replace(chosen,**kwargs)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','requires LX2 job')
class BF16ChoiceNativeTests(unittest.TestCase):
    def test_automatic_guards_reload_graph_and_explicit_schedule(self):
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'bf16-choice'
        compiler = Compiler(cache_dir=root/'cache')
        dtype = bfloat16_dtype()
        with NativePool(32,compiler=compiler) as pool, ExitStack() as forbidden:
            # Targets without native BF16 retain the exact-widening fallback.
            target = replace(pool.target, features=tuple(f for f in pool.target.features if f != 'sme-b16f32'))
            for name in ('aks.auto_schedule.tune','aks.auto_schedule.tune_cached',
                         'aks.source_tuning.tune_source','aks.tuning.tune','aks.native_timing.NativeTimer.measure'):
                forbidden.enter_context(patch(name,side_effect=AssertionError('profiling forbidden')))
            for backend in ('llvm','c'):
                for m,n,k in ((257,511,129),(384,640,193)):
                    a = (np.arange(m*k).reshape(m,k)%7-3).astype(dtype)
                    b = (np.arange(k*n).reshape(k,n)%5-2).astype(dtype)
                    expected = a.astype('f8') @ b.astype('f8')
                    case = root/f'{backend}-{m}-{n}-{k}'
                    with jit(matmul,compiler=compiler,backend=backend,pool=pool,target=target) as fn:
                        compiled = fn.compile(a,b)
                        choice = compiled.executable
                        self.assertIs(type(choice),ChoiceExecutable)
                        self.assertTrue(choice.branches[0].schedule._compact_bf16_rhs)
                        self.assertIs(choice.branches[0],choice.branches[1])
                        self.assertLess(choice.branches[0].workspace_bytes,choice.branches[-1].workspace_bytes)
                        output = guarded_empty((m,n),'f4')
                        workspace = guarded_empty((compiled.workspace_bytes,),'u1')
                        for layout in ('C','F','reverse','slice'):
                            right = b if layout=='C' else np.asfortranarray(b) if layout=='F' else (
                                b[:,::-1].copy()[:,::-1] if layout=='reverse' else np.repeat(b,2,axis=1)[:,::2])
                            with compiled.prepare(a,right,outputs=output.array,workspace=workspace.array) as call:
                                self.assertIs(call.native_call.executable,choice.branches[0 if layout in ('C','reverse') else -1])
                                for scale in (-1,1):
                                    a *= -1
                                    with patch.object(StrideChoice,'select',side_effect=AssertionError('replay selected')):
                                        call()
                                    np.testing.assert_array_equal(output.array,expected*scale)
                                    output.check(); workspace.check()
                        bundle = compiled.export(case/'function')
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                            with load_function(bundle,pool=pool) as loaded:
                                for right in (b,np.asfortranarray(b),b[:,::-1].copy()[:,::-1]):
                                    np.testing.assert_array_equal(loaded(a,right),expected)
                        with compiled.prepare(a,b) as prepared:
                            self.assertEqual(prepared.native_call.workspace.nbytes,choice.branches[0].workspace_bytes)
                            graph = pool.prepare_sequence((prepared.native_call,))
                            graph()
                            np.testing.assert_array_equal(prepared.native_call.outputs[0],expected)
                        small = guarded_empty((choice.branches[0].workspace_bytes,),'u1')
                        with compiled.prepare(a,b,workspace=small.array) as prepared:
                            prepared()
                            np.testing.assert_array_equal(prepared.native_call.outputs[0],expected)
                            small.check()
                        with self.assertRaisesRegex(ValueError,'workspace'):
                            compiled.prepare(a,np.asfortranarray(b),workspace=small.array)
                        with patch('aks.default_plan_choice.with_default_choice',side_effect=AssertionError('explicit overridden')):
                            with jit(matmul,compiler=compiler,backend=backend,pool=pool,schedule=choice.schedule) as explicit:
                                self.assertNotIsInstance(explicit.compile(a,b).executable,ChoiceExecutable)

    def test_internal_storage_preserves_ordered_rounding_and_special_values(self):
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'bf16-choice-rounding'
        compiler = Compiler(cache_dir=root/'cache')
        dtype = bfloat16_dtype()
        rng = np.random.default_rng(912)
        a = np.ldexp(rng.integers(-127,128,(17,31)).astype('f4'),rng.integers(-30,31,(17,31))).astype(dtype)
        b = np.ldexp(rng.integers(-127,128,(31,35)).astype('f4'),rng.integers(-30,31,(31,35))).astype(dtype)
        schedule = Schedule(matrix_engine='sme',tile=(32,32,32),pack_rhs=True,_compact_bf16_rhs=True)
        for backend in ('llvm','c'):
            for special in (False,True):
                if special:
                    a[0,:4] = (0.,-0.,np.inf,np.nan)
                    b[:4,0] = (-0.,0.,-np.inf,np.nan)
                for left,right in ((a,b),(a[:,::-1],b[::-1,::-1])):
                    expected = ordered_reference(left,right)
                    with jit(matmul,compiler=compiler,backend=backend,schedule=schedule) as fn:
                        actual = fn(left,right)
                    np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
                    mask = ~np.isnan(expected)
                    np.testing.assert_array_equal(actual.view('u4')[mask],expected.view('u4')[mask])
