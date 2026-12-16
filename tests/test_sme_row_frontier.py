"""Common pointwise cuts preserve all uses and the reduction evaluation order."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.sme_row_frontier import export_frontier
from test_auto_schedule import TARGET
from test_sme_buffered_rows import case, composition
from test_sme_row import operations
from test_sme_streamed_reduction import schedule


def candidate():
    return patch('aks.sme_row_frontier.export_frontier',
                 side_effect=lambda lowerer: export_frontier(lowerer, enabled=True))


def baseline():
    return patch('aks.sme_row_frontier.export_frontier', side_effect=lambda lowerer: lowerer.dot)


def graph_case(dtype='f32', shape=(17, 129, 33), kind='layernorm'):
    # The extra INT32 output intentionally bypasses the candidate FP32 cut.
    return case(dtype, shape, kind, extras=False)


class RowFrontierTests(unittest.TestCase):
    def test_closed_cut_and_bypassing_uses(self):
        a, b, bias = input_tensor('a', (7, 5)), input_tensor('b', (5, 129)), input_tensor('bias', (129,))
        dot = a @ b
        z = dot * .25 + bias
        out = z - z.sum(1, keepdims=True)
        def pick(outputs):
            return export_frontier(SimpleNamespace(dot=dot,kernel=Kernel('cut', outputs)),enabled=True)
        self.assertIs(pick((out,)), z)
        self.assertIs(pick((out,dot)), dot)
        self.assertIs(pick((out,dot.sum(1))), dot)
        self.assertIs(pick((out,dot*.5)), dot)
        self.assertIs(pick((out,z)), z)
        self.assertIs(pick((z.exp()-z.exp().sum(1,keepdims=True),)), z)

    def test_changed_frontier_preserves_storage_exports_and_reductions(self):
        for dtype in ('f32', 'f16', 'i8'):
            for kind in ('layernorm', 'softmax'):
                graph, _ = graph_case(dtype, kind=kind)
                with baseline(): old = lower_sme(graph, schedule(dtype), TARGET)
                with candidate():
                    new = lower_sme(graph, schedule(dtype), TARGET)
                self.assertEqual(old.workspace_bytes, new.workspace_bytes)
                before, after = [list(operations(p.body)) for p in (old,new)]
                for op in ('arm_za_read','arm_horizontal_sum','arm_horizontal_tree_sum','reduce_group'):
                    self.assertEqual(sum(i.op==op for i in before),sum(i.op==op for i in after))
                for emitter in (ArmCEmitter, ArmLLVMEmitter):
                    self.assertNotEqual(emitter().emit(old), emitter().emit(new))

    def test_raw_product_escape_keeps_sources(self):
        graph, _ = case('i8')
        with baseline(): old = lower_sme(graph, schedule('i8'), TARGET)
        with candidate():
            new = lower_sme(graph, schedule('i8'), TARGET)
        for emitter in (ArmCEmitter, ArmLLVMEmitter):
            self.assertEqual(emitter().emit(old), emitter().emit(new))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','requires scheduled SME execution')
class NativeRowFrontierTests(unittest.TestCase):
    def test_replay_tails_special_values_and_export(self):
        from aks import ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'row-frontier'; root.mkdir(parents=True)
        compiler=Compiler(cache_dir=root/'cache')
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for backend in ('c','llvm'):
                for dtype in ('f32','f16','bf16','i8'):
                    for shape,kind,options in (
                        ((17,129,33),'softmax',{}), ((33,65,0),'layernorm',{}),
                        ((65,257,17),'layernorm',{'tile_group':(2,2)})):
                        graph,values=graph_case(dtype,shape,kind)
                        values={name:array[...,::-1] for name,array in values.items()}
                        calls,guards=[] ,[]
                        for enabled in (False,True):
                            with candidate() if enabled else baseline():
                                exe=composition(graph,compiler,pool.target,backend,matrix=schedule(dtype,**options)).build(compiler,pool=pool)
                            outputs=[guarded_empty(n.shape,n.dtype.numpy_name) for n in graph.outputs]
                            work=guarded_empty((exe.workspace_bytes,),'u1'); guards.extend([*outputs,work])
                            calls.append(exe.prepare(**values,outputs=tuple(g.array[...,::-1] for g in outputs),
                                workspace=work.array,buffer_checks='native',dispatch='native'))
                        def check():
                            with np.errstate(all='ignore'): expected=graph.interpret(**values)
                            pairs=[call() for call in calls]
                            for before,after,reference in zip(*pairs,expected):
                                np.testing.assert_array_equal(before,after)
                                finite=np.isfinite(before)
                                np.testing.assert_array_equal(before.view('u4')[finite],after.view('u4')[finite])
                                np.testing.assert_allclose(after,reference,rtol=4e-4,atol=4e-4,equal_nan=True)
                            for guard in guards: guard.check()
                        check(); values['a'][...]=-values['a']; check()
                        if shape==(17,129,33):
                            values['bias'][::31]=np.nan; values['bias'][1::47]=np.inf; check()
                            bindings=dict(values,**{'out'+str(i):v for i,v in enumerate(calls[1].outputs)})
                            directory=root/(backend+'-'+dtype+'-export')
                            export_program(calls[1].graph,directory,bindings=bindings)
                            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                                with ProgramBundle(directory).prepare(bindings,pool=pool) as loaded:
                                    values['bias'][...]=.125
                                    loaded()
                            with np.errstate(all='ignore'): expected=graph.interpret(**values)
                            for actual,reference in zip(calls[1].outputs,expected):
                                np.testing.assert_allclose(actual,reference,rtol=4e-4,atol=4e-4,equal_nan=True)
                            for guard in guards: guard.check()
                        print('ROW_FRONTIER_NATIVE_PASS',backend,dtype,shape,flush=True)
