"""Every member of a grouped cached-row reduction must produce its result."""
from contextlib import ExitStack
from itertools import product
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel,Schedule,input_tensor

def expression(x):
    p=(x*.01).exp()
    return p/(p.sum(1,keepdims=True)+p.max(1,keepdims=True)+p.min(1,keepdims=True))

class RowCacheGroupResultsTests(unittest.TestCase):
    def test_grouped_sum_extrema_emit_all_statistics(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter,VectorLLVMEmitter
        from llvmlite import binding
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        for width,tile in product((129,257),(16,32)):
            graph=Kernel('cached_statistics',expression(input_tensor('x',(7,width))))
            program=lower_sve(graph,Schedule(matrix_engine='sve',tile=(1,tile,1),workspace_reuse=True),TARGET)
            self.assertTrue(any(i.attrs.get('row_cache_slots') for i in walk(program.body)))
            VectorCEmitter().emit(program)
            binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeRowCacheGroupResultsTests(unittest.TestCase):
    def test_normal_entry_group_results_replay_and_deployment(self):
        from aks import jit,FunctionBundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'cached-statistics'
        compiler=Compiler(cache_dir=root/'cache');rng=np.random.default_rng(261106)
        for backend,dimensions in product(('c','llvm'),((129,16),(257,32))):
            width,tile=dimensions
            schedule=Schedule(matrix_engine='sve',tile=(1,tile,1),workspace_reuse=True)
            source=guarded_copy(rng.normal(0,.2,(7,width)).astype('f4'))
            with ExitStack() as stack:
                calls=[];guards=[];executables=[]
                for cached in (False,True):
                    from contextlib import nullcontext
                    with nullcontext() if cached else patch('aks.sve_row_cache.lower_cached_rows',return_value=None):
                        fn=stack.enter_context(jit(expression,compiler=compiler,backend=backend,schedule=schedule))
                        exe=fn.compile(source.array)
                    output=guarded_empty(source.array.shape,'f4')
                    workspace=guarded_empty((exe.workspace_bytes,),'u1');guards.extend((output,workspace))
                    calls.append(stack.enter_context(exe.prepare(source.array,outputs=output.array,workspace=workspace.array)))
                    executables.append(exe)
                for special in (False,True):
                    source.array[:]=rng.normal(0,.2,source.array.shape)
                    if special:
                        source.array[0,0]=np.nan;source.array[1,0]=np.inf;source.array[2,0]=-np.inf
                    graph=Kernel('reference',expression(input_tensor('x',source.array.shape)))
                    with np.errstate(invalid='ignore'):expected,=graph.interpret(x=source.array)
                    for call in calls:
                        call()
                        np.testing.assert_allclose(call.outputs,expected,rtol=4e-6,atol=2e-6)
                    a,b=calls[0].outputs,calls[1].outputs
                    np.testing.assert_array_equal(a,b)
                    finite=np.isfinite(a)
                    np.testing.assert_array_equal(a.view('u4')[finite],b.view('u4')[finite])
                    for guarded in (source,*guards):guarded.check()
                saved=executables[1].export(root/(backend+'-'+str(tile)))
                with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('deployment compiled')):
                    with FunctionBundle(saved).load() as deployed:actual=deployed(source.array)
                np.testing.assert_array_equal(actual,calls[1].outputs)
