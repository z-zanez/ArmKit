"""Expensive matrix consumers retain their reduction/packing fusion frontier."""
from contextlib import ExitStack, nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, input_tensor, jit, kernel, load_block, store_block
from aks.region_epilogue import reduction_math_frontiers


def reduced_activation(a: Buffer, b: Buffer, factor: Buffer, out: Buffer,
                       total: Buffer, count, kind=0):
    for i in range(count):
        left = load_block(a, (0, 0), a.shape)
        right = load_block(b, (0, 0), b.shape)
        offset = load_block(factor, (0, 0), factor.shape)
        value = left @ right + offset
        if kind == 0:
            value = value.exp()
        elif kind == 1:
            value = value.tanh()
        else:
            value = (value.abs() + 1).log()
        store_block(out, (0, 0), value)
        store_block(total, (0, 0), value.sum(0, keepdims=True, order='ordered'))


def preceding():
    return patch('aks.region_epilogue.reduction_math_frontiers', return_value=set())


class MathFrontierTests(unittest.TestCase):
    def test_reductions_views_and_matrix_boundaries(self):
        a, b = input_tensor('a', (17, 33)), input_tensor('b', (33, 19))
        p = (a @ b).exp()
        self.assertEqual(reduction_math_frontiers(((p,), (p.sum(0),))), {p})
        self.assertEqual(reduction_math_frontiers(((p,), (p.T.sum(1),))), {p})
        self.assertEqual(reduction_math_frontiers(((p,),)), set())
        next_product = p @ input_tensor('c', (19, 11))
        self.assertEqual(reduction_math_frontiers(((next_product.sum(0),),)), set())

    def test_native_math_leaves_streaming_epilogue(self):
        from aks.arm import lower_sme
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from aks.source_memory import buffer_input
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET
        from test_bounded_regions import schedule
        from llvmlite import binding
        for kind in (0, 1, 2):
            graph = kernel(reduced_activation).trace(buffer_input('a',(17,19),'bf16'),
                buffer_input('b',(19,33),'bf16'),buffer_input('factor',(17,33)),
                buffer_input('out',(17,33)),buffer_input('total',(1,33)),
                input_tensor('count',(),'i32'),kind=kind)
            observed=[]
            from aks.region_epilogue import plan_epilogue
            def inspect(*args, **kwargs):
                plan=plan_epilogue(*args,**kwargs)
                if plan is not None:
                    observed.extend(n.op for n in plan.selected)
                return plan
            with patch('aks.region_epilogue.plan_epilogue',side_effect=inspect):
                program=lower_sme(graph,schedule(True),TARGET)
            self.assertNotIn(('exp','tanh','log')[kind],observed)
            self.assertTrue(any(i.op=='arm_stream' for i in walk(program.body)))
            ArmCEmitter().emit(program)
            binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled LX2 required')
class NativeMathFrontierTests(unittest.TestCase):
    def test_both_backends_replays_tails_and_special_values(self):
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'math-frontier')
        rng=np.random.default_rng(261102)
        for backend in ('c','llvm'):
            for dtype in (np.dtype('f4'), bfloat16_dtype()):
                for kind in (0,1,2):
                    a=guarded_copy(rng.normal(0,.1,(17,19)).astype(dtype))
                    b=guarded_copy(rng.normal(0,.1,(19,33)).astype(dtype))
                    factor=guarded_copy(rng.normal(0,.1,(17,33)).astype('f4'))
                    count=np.array(1,'i4')
                    with ExitStack() as stack:
                        calls,results,guards=[],[],[a,b,factor]
                        for active in (False,True):
                            out,total=guarded_empty((17,33),'f4'),guarded_empty((1,33),'f4')
                            with nullcontext() if active else preceding():
                                fn=stack.enter_context(jit(reduced_activation,compiler=compiler,backend=backend))
                                built=fn.compile(a.array,b.array,factor.array,out.array,total.array,count,kind=kind)
                            ws=guarded_empty((built.workspace_bytes,),'u1')
                            call=stack.enter_context(built.prepare(a.array,b.array,factor.array,
                                out.array,total.array,count,kind=kind,workspace=ws.array))
                            calls.append(call);results.append((out.array,total.array));guards.extend((out,total,ws))
                        for replay in range(4):
                            count[...]=(-1,1,3,1)[replay]
                            factor.array[...]=rng.normal(0,.1,factor.array.shape)
                            if replay==3:
                                factor.array.flat[:8]=[np.nan,np.inf,-np.inf,0.,-0.,1e-38,-90.,90.]
                            for out,total in results:
                                out.fill(1234);total.fill(1234)
                            for call in calls:call()
                            for old,new in zip(*results):
                                np.testing.assert_allclose(old,new,rtol=3e-6,atol=3e-6,equal_nan=True)
                            if replay in (1,2):
                                z=a.array.astype('f8')@b.array.astype('f8')+factor.array
                                expected=np.exp(z) if kind==0 else np.tanh(z) if kind==1 else np.log(np.abs(z)+1)
                                np.testing.assert_allclose(results[1][0],expected,rtol=.005,atol=3e-6)
                                np.testing.assert_allclose(results[1][1],expected.sum(0,keepdims=True),rtol=.005,atol=3e-6)
                            for guard in guards:guard.check()


if __name__=='__main__':
    unittest.main()
