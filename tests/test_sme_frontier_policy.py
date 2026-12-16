"""Consumer-demand policy over the common pointwise export frontier."""
from contextlib import nullcontext
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.sme_row_frontier import automatic_frontier
from test_auto_schedule import TARGET
from test_sme_buffered_rows import case, composition
from test_sme_row_frontier import baseline, candidate
from test_sme_streamed_reduction import schedule


def automatic():
    return patch('aks.sme_row_frontier.export_frontier', side_effect=automatic_frontier)


def policy_case(dtype='f32', shape=(17,193,33), kind='lognorm'):
    graph, values = case(dtype,shape,'softmax',extras=False)
    nodes={node.attr('name'):node for node in graph.inputs}
    dot=nodes['a']@nodes['b']
    z=(dot.cast('f32') if dtype=='i8' else dot)*.03125+nodes['bias']
    if kind=='lognorm':
        u=(z.abs()+1.).log()
        out=u/(u.sum(1,keepdims=True)+.25)
    elif kind=='tanhnorm':
        u=z.tanh()
        out=u/(u.abs().sum(1,keepdims=True)+1.)
    elif kind=='range':
        out=(z-z.min(1,keepdims=True))/(z.max(1,keepdims=True)-z.min(1,keepdims=True)+1.)
    elif kind=='ordered':
        u=(z-z.max(1,keepdims=True)).exp()
        out=u/u.sum(1,keepdims=True,order='ordered')
    else:
        raise ValueError(kind)
    return Kernel('consumer_'+kind,out),values


class FrontierPolicyTests(unittest.TestCase):
    def test_selected_and_rejected_sources(self):
        for kind in ('softmax','layernorm','lognorm','tanhnorm','range','ordered'):
            for dtype in ('f32','f16','i8'):
                graph,_=(case(dtype,kind=kind,extras=False) if kind in ('softmax','layernorm') else policy_case(dtype,kind=kind))
                with baseline(): old=lower_sme(graph,schedule(dtype),TARGET)
                with candidate(): proposed=lower_sme(graph,schedule(dtype),TARGET)
                with automatic(): selected=lower_sme(graph,schedule(dtype),TARGET)
                expected=proposed if kind in ('softmax','lognorm') else old
                normal=lower_sme(graph,schedule(dtype),TARGET)
                for emitter in (ArmCEmitter,ArmLLVMEmitter):
                    self.assertEqual(emitter().emit(selected),emitter().emit(expected),(kind,dtype))
                    self.assertEqual(emitter().emit(normal),emitter().emit(expected),(kind,dtype,'default'))
                self.assertEqual(old.workspace_bytes,selected.workspace_bytes)

    def test_names_do_not_select_and_analysis_does_not_allocate(self):
        for name,kind in (('softmax','range'),('ordinary','lognorm')):
            graph,_=policy_case(kind=kind); graph=Kernel(name,graph.outputs)
            dot=next(n for n in graph.nodes if n.op=='matmul')
            fake=SimpleNamespace(dot=dot,kernel=graph,lanes=16,schedule=schedule('f32'))
            selected=automatic_frontier(fake)
            self.assertEqual(selected is dot,kind=='range')
            self.assertFalse(hasattr(fake,'workspace_bytes'))
            fake.lanes=8
            self.assertIs(automatic_frontier(fake),dot)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','requires scheduled SME execution')
class NativeFrontierPolicyTests(unittest.TestCase):
    def test_default_shared_outputs(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        from test_sme_row_outputs import multiple_case
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'frontier-shared'; root.mkdir(parents=True)
        compiler=Compiler(cache_dir=root/'cache')
        with NativePool(2,compiler=compiler,placement='single-numa') as pool:
            for backend in ('c','llvm'):
                for dtype in ('f32','bf16'):
                    graph,values=multiple_case(dtype,(35,193,33),'softmax')
                    values={n:a[...,::-1] for n,a in values.items()}
                    calls,guards=[],[]
                    for enabled in (False,True):
                        with baseline() if not enabled else nullcontext():
                            exe=composition(graph,compiler,pool.target,backend).build(compiler,pool=pool)
                        outputs=[guarded_empty(n.shape,n.dtype.numpy_name) for n in graph.outputs]
                        work=guarded_empty((exe.workspace_bytes,),'u1'); guards.extend([*outputs,work])
                        calls.append(exe.prepare(**values,outputs=tuple(g.array[...,::-1] for g in outputs),
                            workspace=work.array,buffer_checks='native',dispatch='native'))
                    for turn in range(2):
                        values['a'][...]=-values['a']
                        expected=graph.interpret(**values); pairs=[call() for call in calls]
                        for old,new,reference in zip(*pairs,expected):
                            np.testing.assert_array_equal(old.view('u4'),new.view('u4'))
                            np.testing.assert_allclose(new,reference,rtol=4e-4,atol=4e-4)
                        for guard in guards: guard.check()
                    print('FRONTIER_SHARED_PASS',backend,dtype,flush=True)

    def test_normal_entry_uses_qualified_policy(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'frontier-default'; root.mkdir(parents=True)
        compiler=Compiler(cache_dir=root/'cache')
        with NativePool(2,compiler=compiler,placement='single-numa') as pool:
            for backend in ('c','llvm'):
                for kind in ('softmax','lognorm','layernorm','tanhnorm'):
                    graph,values=(case('f32',(35,193,33),kind,extras=False)
                                  if kind in ('softmax','layernorm') else policy_case('f32',(35,193,33),kind))
                    exe=composition(graph,compiler,pool.target,backend).build(compiler,pool=pool)
                    guards=[guarded_empty(n.shape,n.dtype.numpy_name) for n in graph.outputs]
                    scratch=guarded_empty((exe.workspace_bytes,),'u1')
                    call=exe.prepare(**values,outputs=tuple(g.array for g in guards),workspace=scratch.array,
                                     buffer_checks='native',dispatch='native')
                    for turn in range(2):
                        values['a'][...]=-values['a']; scratch.array.fill(0xA5)
                        actual=call(); expected=graph.interpret(**values)
                        for a,e in zip(actual,expected):
                            np.testing.assert_allclose(a,e,rtol=4e-4,atol=4e-4)
                        for guard in [*guards,scratch]: guard.check()
                    print('FRONTIER_DEFAULT_PASS',backend,kind,flush=True)

    def test_new_consumers_and_replay(self):
        from aks import ProgramBundle,export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'frontier-policy'; root.mkdir(parents=True)
        compiler=Compiler(cache_dir=root/'cache')
        with NativePool(2,compiler=compiler,placement='single-numa') as pool:
            for backend in ('c','llvm'):
                for dtype in ('f32','bf16','i8'):
                    for shape,kind in (((17,193,33),'lognorm'),((17,193,33),'tanhnorm'),
                                       ((17,193,33),'range'),((1,769,0),'lognorm')):
                        graph,values=policy_case(dtype,shape,kind)
                        values={n:a[...,::-1] for n,a in values.items()}
                        calls,guards=[],[]
                        for enabled in (False,True):
                            with baseline() if not enabled else nullcontext():
                                exe=composition(graph,compiler,pool.target,backend).build(compiler,pool=pool)
                            outputs=[guarded_empty(n.shape,n.dtype.numpy_name) for n in graph.outputs]
                            scratch=guarded_empty((exe.workspace_bytes,),'u1'); guards.extend([*outputs,scratch])
                            calls.append(exe.prepare(**values,outputs=tuple(g.array[...,::-1] for g in outputs),
                                workspace=scratch.array,buffer_checks='native',dispatch='native'))
                        def check():
                            with np.errstate(all='ignore'): reference=graph.interpret(**values)
                            result=[call() for call in calls]
                            for old,new,expected in zip(*result,reference):
                                np.testing.assert_array_equal(old,new)
                                finite=np.isfinite(old)
                                np.testing.assert_array_equal(old.view('u4')[finite],new.view('u4')[finite])
                                np.testing.assert_allclose(new,expected,rtol=4e-4,atol=4e-4,equal_nan=True)
                            for guard in guards: guard.check()
                        check(); values['a'][...]=-values['a']; check()
                        if kind=='tanhnorm':
                            values['bias'][::31]=np.nan; values['bias'][1::47]=np.inf; check()
                        if kind=='lognorm' and shape[0]>1:
                            bindings=dict(values,**{'out'+str(i):v for i,v in enumerate(calls[1].outputs)})
                            export=root/(backend+'-'+dtype)
                            export_program(calls[1].graph,export,bindings=bindings)
                            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                                with ProgramBundle(export).prepare(bindings,pool=pool) as loaded:
                                    values['bias'][...]=.125; loaded()
                            expected=graph.interpret(**values)
                            for actual,wanted in zip(calls[1].outputs,expected):
                                np.testing.assert_allclose(actual,wanted,rtol=4e-4,atol=4e-4)
                            for guard in guards: guard.check()
                        print('FRONTIER_POLICY_NATIVE_PASS',backend,dtype,shape,kind,flush=True)
