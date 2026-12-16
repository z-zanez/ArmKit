"""Structured row caches are budgeted by physical rows, not full tensors."""
from contextlib import nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Buffer, Kernel, arange, for_loop, input_tensor, load, store
from test_reassociated_regions import recurrence as fast_recurrence, schedule
from test_bounded_regions import recurrence as ordered_recurrence


def previous():
    from aks import bounded_regions
    original = bounded_regions.lower_island
    def whole_tensor_gate(driver, groups, start, outputs, shared, **kwargs):
        if not shared:
            return None
        return original(driver, groups, start, outputs, shared, **kwargs)
    return patch('aks.bounded_regions.lower_island', whole_tensor_gate)


def graph(rows=64, width=1024, kind='softmax', ordered=False, matrix=False):
    if kind == 'two-caches':
        x = input_tensor('x', (rows, width))
        count = input_tensor('count', (), 'i32')
        def body(i, z):
            p, q = (z * .1).sin(), (z * .01).exp()
            order = 'ordered' if ordered else 'reassociated'
            return (p / (1 + abs(p.sum(1, keepdims=True, order=order)))
                    + q / (1 + abs(q.sum(1, keepdims=True, order=order))))
        return Kernel('two_cached_reductions', for_loop(count, x, body))
    if ordered:
        return ordered_recurrence(rows, width, kind=kind, matrix=matrix)
    return fast_recurrence(rows, width, kind=kind, matrix=matrix)


def strided_source(a: Buffer, out: Buffer, count, limit, enabled):
    rows=arange(0,a.shape[0]).reshape(a.shape[0],1)
    columns=arange(0,a.shape[1]//2).reshape(1,a.shape[1]//2)
    indices=rows*a.shape[1]+columns*2
    if enabled:
        value=load(a,indices)
        remaining=count
        while remaining>0:
            assert remaining<=limit, 'row-cache budget'
            p=(value-value.max(1,keepdims=True)).exp()
            value=p/p.sum(1,keepdims=True)
            remaining=remaining-1
        store(a,indices,0)
        store(out,indices,value)


class RowCacheBudgetTests(unittest.TestCase):
    def test_two_caches_account_for_both_interleaved_rows(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        from llvmlite import binding
        from aks.bounded_regions import RowIsland
        reserve = RowIsland.reserve_workspace
        for width in (1024, 4097):
            for ordered in (False, True):
                # Ordered cases retain an existing full-cache replacement;
                # newly exposed ordered regions are deliberately unchanged.
                rows = 2 if ordered else 17
                allocations = []
                def record(owner, size, **kwargs):
                    allocations.append(((size + 63) // 64) * 64)
                    return reserve(owner, size, **kwargs)
                with patch.object(RowIsland, 'reserve_workspace', record):
                    program = lower_sve(graph(rows, width, kind='two-caches', ordered=ordered),
                                        schedule(), TARGET)
                islands = [i for i in walk(program.body) if i.attrs.get('bounded_row_island')]
                self.assertTrue(islands)
                self.assertTrue(all(i.attrs['bounded_row_island'] == 2 for i in islands))
                self.assertEqual(any(i.attrs.get('interleaved_island_rows') for i in islands),
                                 ordered)
                contexts = 2 if ordered else 1
                self.assertEqual(len(allocations), 2 * contexts)
                self.assertEqual(sum(allocations), 2 * contexts * ((width * 4 + 63) // 64) * 64)
                self.assertLessEqual(sum(allocations), contexts * 65536)
                ArmCEmitter().emit(program)
                binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    def test_large_logical_tensor_uses_bounded_physical_cache(self):
        from aks.arm import lower_sve, lower_sme
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        from llvmlite import binding
        for rows, width in ((64, 1024), (256, 129), (17, 1024), (17, 4097)):
            for ordered in (False, True):
                value = graph(rows, width, ordered=ordered)
                with previous():
                    before = lower_sve(value, schedule(), TARGET)
                after = lower_sve(value, schedule(), TARGET)
                self.assertFalse(any(i.attrs.get('bounded_row_island') for i in walk(before.body)))
                self.assertEqual(any(i.attrs.get('bounded_row_island') for i in walk(after.body)),
                                 not ordered)
                if ordered:
                    self.assertEqual(ArmCEmitter().emit(before), ArmCEmitter().emit(after))
                    self.assertEqual(ArmLLVMEmitter().emit(before), ArmLLVMEmitter().emit(after))
                # There may be two independent row contexts for ordered sums.
                self.assertLessEqual(after.workspace_bytes-before.workspace_bytes, 4*width*2+512)
                ArmCEmitter().emit(after)
                binding.parse_assembly(ArmLLVMEmitter().emit(after)).verify()
        program = lower_sme(graph(17, 1024, matrix=True), schedule(True), TARGET)
        self.assertTrue(any(i.attrs.get('bounded_row_island') for i in walk(program.body)))

    def test_small_accepted_regions_are_identical(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from test_auto_schedule import TARGET
        for kind in ('softmax', 'nested'):
            for ordered in (False, True):
                value = graph(17, 129, kind=kind, ordered=ordered)
                with previous():
                    before = lower_sve(value, schedule(), TARGET)
                after = lower_sve(value, schedule(), TARGET)
                self.assertEqual(after.workspace_bytes,before.workspace_bytes)
                for emitter in (ArmCEmitter, ArmLLVMEmitter):
                    self.assertEqual(emitter().emit(before),emitter().emit(after))

    def test_no_reuse_and_oversized_rows_do_not_gain_caches(self):
        from aks.arm import lower_sve
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        count=input_tensor('count', (), 'i32')
        x=input_tensor('x', (64,1024))
        no_reuse=Kernel('single_consumer',for_loop(count,x,
            lambda i,z: (z-z.max(1,keepdims=True)).exp()))
        for value in (no_reuse,graph(2,16385)):
            program=lower_sve(value,schedule(),TARGET)
            self.assertFalse(any(i.attrs.get('bounded_row_island') for i in walk(program.body)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeRowCacheBudgetTests(unittest.TestCase):
    def test_two_caches_multiple_reductions(self):
        import numpy as np
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'two-row-caches')
        rng = np.random.default_rng(241041)
        for width in (1024, 4097):
            for ordered in (False, True):
                rows = 2 if ordered else 17
                value = graph(rows, width, kind='two-caches', ordered=ordered)
                for backend in ('llvm', 'c'):
                    x = guarded_copy(rng.normal(0, .2, (rows, width)).astype('f4'))
                    count = np.array(3, 'i4')
                    calls, guards = [], []
                    for enabled in (False, True):
                        with nullcontext() if enabled else previous():
                            exe = compiler.build(value, backend=backend, schedule=schedule())
                        out = guarded_empty((rows, width), 'f4')
                        work = guarded_empty((exe.workspace_bytes,), 'u1')
                        calls.append(exe.prepare(x=x.array, count=count,
                                                 outputs=(out.array,), workspace=work.array))
                        guards.append((out, work))
                    for steps in (0, 1, 3):
                        count[...] = steps
                        x.array[...] = rng.normal(0, .2, x.array.shape)
                        for call in calls: call()
                        np.testing.assert_allclose(guards[0][0].array, guards[1][0].array,
                                                   rtol=2e-6, atol=2e-7)
                        expected, = value.interpret(x=x.array, count=count)
                        np.testing.assert_allclose(guards[1][0].array, expected,
                                                   rtol=2e-5, atol=2e-7)
                        x.check()
                        for pair in guards:
                            for guard in pair: guard.check()

    def test_source_effects_with_strided_buffers(self):
        import numpy as np
        from contextlib import ExitStack
        from aks import jit
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'row-budget-source')
        rng=np.random.default_rng(241034)
        for backend in ('llvm','c'):
            with ExitStack() as stack:
                calls, data, outputs=[],[],[]
                count,limit,enabled=np.array(0,'i4'),np.array(3,'i4'),np.array(True,'?')
                for optimized in (False,True):
                    a=np.full((64,2048),-13.,'f4')
                    out=np.full((64,2048),-17.,'f4')
                    with nullcontext() if optimized else previous():
                        entry=stack.enter_context(jit(strided_source,compiler=compiler,backend=backend))
                        call=stack.enter_context(entry.prepare(a,out,count,limit,enabled))
                    calls.append(call)
                    data.append(a)
                    outputs.append(out)
                for active,steps,bound in ((True,0,3),(True,3,3),(True,3,2),(False,3,3)):
                    original=rng.normal(0,.2,(64,1024)).astype('f4')
                    enabled[...],count[...],limit[...]=active,steps,bound
                    for a,out,call in zip(data,outputs,calls):
                        a[:,::2]=original
                        out[:,::2]=-1
                        if active and steps>bound:
                            with self.assertRaises(Exception): call()
                        else:
                            call()
                        np.testing.assert_array_equal(a[:,1::2],-13.)
                        np.testing.assert_array_equal(out[:,1::2],-17.)
                    np.testing.assert_array_equal(*data)
                    np.testing.assert_allclose(*outputs,rtol=2e-6,atol=2e-7)
                    if not active or steps>bound:
                        np.testing.assert_array_equal(data[1][:,::2],original)
                        np.testing.assert_array_equal(outputs[1][:,::2],-1.)
                    else:
                        np.testing.assert_array_equal(data[1][:,::2],0.)
                        expected=original.astype('f8')
                        for _ in range(steps):
                            expected=np.exp(expected-expected.max(1,keepdims=True))
                            expected/=expected.sum(1,keepdims=True)
                        np.testing.assert_allclose(outputs[1][:,::2],expected,rtol=2e-5,atol=2e-7)

    def test_recurrence_reference_guards_and_special_values(self):
        import numpy as np
        from aks import bfloat16_dtype, OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'row-budget'
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(241033)
        for backend in ('llvm','c'):
            for rows,width,ordered,kind,matrix in ((64,1024,False,'softmax',False),
                    (129,257,True,'nested',False),(17,1024,False,'softmax',True)):
                value=graph(rows,width,kind=kind,ordered=ordered,matrix=matrix)
                executables=[]
                for enabled in (False,True):
                    with nullcontext() if enabled else previous():
                        exe=compiler.build(value,backend=backend,schedule=schedule(matrix))
                    path=root/f'{backend}-{rows}-{width}-{ordered}-{enabled}'
                    export_bundle(exe,path)
                    executables.append(OperatorBundle(path).load())
                inputs=dict(x=guarded_copy(rng.normal(0,.2,(rows,width)).astype('f4')),
                            count=guarded_copy(np.array(0,'i4')))
                inputs['b' if ordered else 'weight']=guarded_copy(
                    rng.normal(0,.02,(width,width)).astype(bfloat16_dtype()))
                arrays={k:v.array for k,v in inputs.items()}
                outputs=[guarded_empty((rows,width),'f4') for e in executables]
                workspaces=[guarded_empty((e.workspace_bytes,),'u1') for e in executables]
                calls=[e.prepare(**arrays,outputs=(o.array,),workspace=w.array)
                       for e,o,w in zip(executables,outputs,workspaces)]
                for count in (0,1,3,2):
                    arrays['count'][...]=count
                    arrays['x'][...]=rng.normal(0,.2,(rows,width))
                    for call in calls: call()
                    np.testing.assert_allclose(outputs[0].array,outputs[1].array,rtol=2e-6,atol=2e-7)
                    expected,=value.interpret(**arrays)
                    np.testing.assert_allclose(outputs[1].array,expected,rtol=.005,atol=3e-5)
                    for buffer in (*inputs.values(),*outputs,*workspaces): buffer.check()
                arrays['x'][0,0],arrays['x'][1,0],arrays['x'][2,0]=np.nan,np.inf,-np.inf
                for call in calls: call()
                np.testing.assert_allclose(outputs[0].array,outputs[1].array,rtol=2e-6,atol=2e-7)
                for buffer in (*inputs.values(),*outputs,*workspaces): buffer.check()


if __name__=='__main__':
    unittest.main()
