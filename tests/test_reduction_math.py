"""Grouped math preserves vector boundaries, update order and retained values."""
from contextlib import nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, for_loop, input_tensor


def previous():
    return patch('aks.reduction_math.plan',return_value=None)


def recurrence(rows=3,width=64,kind='normalize',order='reassociated'):
    x=input_tensor('x',(rows,width))
    count=input_tensor('count',(),'i32')
    def body(i,value):
        p=value.exp()
        total=p.sum(1,keepdims=True,order=order)
        if kind=='shared':
            total=total+(p*p).sum(1,keepdims=True,order=order)*.001
        return p/total
    return Kernel('staged_math_recurrence',for_loop(count,x,body))


def reduction(width=64,shared=False,order='reassociated',rows=3):
    x=input_tensor('x',(rows,width))
    p=x.exp()
    result=(p.sum(1,keepdims=True,order=order),p)
    if shared:
        result=(result[0],(p*p).sum(1,keepdims=True,order=order),p)
    return Kernel('staged_math_reduction',result)


def schedule():
    return Schedule(matrix_engine='sve',tile=(1,16,1),workspace_reuse=True)


class ReductionMathContracts(unittest.TestCase):
    def test_selection_and_strict_identity(self):
        from dataclasses import replace
        from aks.arm import lower_sve
        from aks.arm_codegen import ArmLLVMEmitter,ArmCEmitter
        from aks.atomic_memory import _walk
        from test_auto_schedule import TARGET
        from llvmlite import binding
        for bits in (128,256,512):
            lanes=bits//32
            target=replace(TARGET,sve_bits=bits)
            for width in (lanes*2-1,lanes*4,lanes*4+3,lanes*8+1):
                for order in ('ordered','reassociated'):
                    graph=recurrence(width=width,order=order)
                    sched=Schedule(matrix_engine='sve',tile=(1,lanes,1),workspace_reuse=True)
                    with previous(): before=lower_sve(graph,sched,target)
                    after=lower_sve(graph,sched,target)
                    selected=any(i.attrs.get('staged_reduction_math') for i in _walk(after.body))
                    self.assertEqual(selected,order=='reassociated' and width>=4*lanes)
                    self.assertEqual(before.workspace_bytes,after.workspace_bytes)
                    if not selected:
                        self.assertEqual(ArmLLVMEmitter().emit(before),ArmLLVMEmitter().emit(after))
                    binding.parse_assembly(ArmLLVMEmitter().emit(after)).verify()
                    ArmCEmitter().emit(after)

    def test_fast_contraction_and_mixed_order_stay_unchanged(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import ArmLLVMEmitter
        from test_auto_schedule import TARGET
        x = input_tensor('x', (3, 129))
        p = x.exp()
        for graph, sched in (
                (Kernel('fast_product', (x*x).sum(1)),
                 Schedule(matrix_engine='sve', tile=(1,16,1), math_mode='fast')),
                (Kernel('mixed_order', (p.sum(1), p.sum(1,order='ordered'))), schedule())):
            with previous(): before = lower_sve(graph,sched,TARGET)
            after = lower_sve(graph,sched,TARGET)
            self.assertEqual(ArmLLVMEmitter().emit(before),ArmLLVMEmitter().emit(after))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled LX2 required')
class ReductionMathNativeTests(unittest.TestCase):
    def test_mixed_extrema_and_retained_producer(self):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'math-extrema')
        rng = np.random.default_rng(242638)
        for backend in ('llvm','c'):
            for width in (64,67,129):
                x = input_tensor('x',(3,width))
                p = x.exp()
                graph = Kernel('staged_extrema',(p.sum(1),p.max(1),p.min(1),p))
                executables = []
                for enabled in (False,True):
                    with nullcontext() if enabled else previous():
                        executables.append(compiler.build(graph,backend=backend,schedule=schedule()))
                for special in (False,True):
                    values = rng.uniform(-2,2,(3,width)).astype('f4')
                    if special:
                        values[0,:5] = [-np.inf,np.inf,np.nan,-104.,88.]
                    results = [exe(x=values) for exe in executables]
                    for before,after in zip(*results):
                        np.testing.assert_array_equal(before,after)
                        finite = np.isfinite(before)&np.isfinite(after)
                        np.testing.assert_array_equal(before[finite].view('u4'),after[finite].view('u4'))

    def test_shared_values_tails_specials_and_recurrence(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'math-cache')
        rng=np.random.default_rng(242636)
        for backend in ('llvm','c'):
            for width in (31,64,67,129,256):
                for kind in ('reduce','shared','normalize','loop_shared'):
                    graph=(reduction(width,shared=kind=='shared') if kind in ('reduce','shared')
                           else recurrence(width=width,kind='shared' if kind=='loop_shared' else 'normalize'))
                    executables=[]
                    for enabled in (False,True):
                        with nullcontext() if enabled else previous():
                            executables.append(compiler.build(graph,backend=backend,schedule=schedule()))
                    for special in (False,True):
                        x=rng.uniform(-2,2,size=(3,width)).astype('f4')
                        if special:
                            x[0,:8]=[-104.,-103.,-88.,-87.,87.,88.,np.nan,np.inf]
                            x[1,:4]=[-np.inf,0.,-0.,1e-40]
                        counts=(0,1,3) if kind not in ('reduce','shared') else (None,)
                        for count in counts:
                            inputs=dict(x=x)
                            if count is not None: inputs['count']=np.array(count,'i4')
                            with np.errstate(all='ignore'):
                                results=[exe(**inputs) for exe in executables]
                            for before,after in zip(*results):
                                np.testing.assert_array_equal(before,after)
                                finite=np.isfinite(before)&np.isfinite(after)
                                np.testing.assert_array_equal(before[finite].view('u4'),after[finite].view('u4'))
