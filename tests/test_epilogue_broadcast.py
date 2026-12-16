"""Retain costly broadcast values only after their dependencies have completed."""
from contextlib import ExitStack, nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, constant_table, input_tensor, jit, kernel, load_block, store_block
from aks.region_epilogue import retain_broadcast


def scaled_projection(a: Buffer, b: Buffer, factor: Buffer, out: Buffer, count, kind=0):
    value = constant_table((0.,)).broadcast_to(out.shape)
    for i in range(count):
        left = load_block(a, (0, 0), a.shape)
        right = load_block(b, (0, 0), b.shape)
        scale = load_block(factor, (0, 0), factor.shape) + i.cast('f32') * .01
        if kind == 0:
            scale = scale.exp()
        elif kind == 1:
            scale = scale.tanh()
        else:
            scale = (scale.abs() + 1).log()
        value = value * .5 + (left @ right) * scale
    store_block(out, (0, 0), value)


def snapshot_scaling(a: Buffer, b: Buffer, factor: Buffer, out: Buffer, count, limit, enabled):
    if enabled:
        scale = load_block(factor, (0, 0), factor.shape)
        value = constant_table((0.,)).broadcast_to(out.shape)
        left_steps = count
        while left_steps > 0:
            assert left_steps > limit, 'broadcast snapshot check'
            left = load_block(a, (0, 0), a.shape)
            right = load_block(b, (0, 0), b.shape)
            store_block(factor, (0, 0), scale * 0)
            value = value * .5 + (left @ right) * (scale + left_steps.cast('f32') * .01).exp()
            store_block(out, (0, 0), value)
            left_steps = left_steps - 1


def previous():
    return patch('aks.region_epilogue.retain_broadcast', return_value=False)


class EpilogueBroadcastTests(unittest.TestCase):
    def test_static_demand_boundaries(self):
        for shape, expected in (((32,1),True), ((1,64),True), ((32,64),False),
                                ((1,1),False), ((7,1),False), ((32,2),False)):
            node = input_tensor('factor', shape).exp()
            self.assertEqual(retain_broadcast(node,(32,64),16),expected)
        self.assertFalse(retain_broadcast(input_tensor('factor',(32,1)) + 1,(32,64),16))
        self.assertFalse(retain_broadcast(input_tensor('factor',(32768,1)).exp(),(32768,2),16))

    def test_epilogue_receives_precomputed_broadcast_leaf(self):
        from aks.arm import lower_sme
        from aks.region_epilogue import plan_epilogue
        from aks.source_memory import buffer_input
        from test_auto_schedule import TARGET
        from test_bounded_regions import schedule
        observed = []
        def inspect(*args,**kwargs):
            plan = plan_epilogue(*args,**kwargs)
            if plan is not None:
                observed.extend(n.op for n in plan.leaves.values())
            return plan
        graph = kernel(scaled_projection).trace(buffer_input('a',(32,64),'bf16'),
            buffer_input('b',(64,64),'bf16'),buffer_input('factor',(32,1)),
            buffer_input('out',(32,64)),input_tensor('count',(),'i32'))
        with patch('aks.region_epilogue.plan_epilogue',side_effect=inspect):
            lower_sme(graph,schedule(True),TARGET)
        self.assertIn('exp',observed)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1','LX2 compute job required')
class NativeEpilogueBroadcastTests(unittest.TestCase):
    def test_special_values_fresh_inputs_and_both_orientations(self):
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'broadcast')
        rng = np.random.default_rng(241211)
        for backend in ('llvm','c'):
            for dtype in ('f4','f2',bfloat16_dtype()):
                for shape in ((17,1),(1,33)):
                    a,b = (rng.normal(0,.1,s).astype(dtype) for s in ((17,19),(19,33)))
                    factor,count = np.zeros(shape,'f4'),np.array(0,'i4')
                    for kind in (0,1,2):
                        with ExitStack() as stack:
                            calls,outputs = [],[]
                            for enabled in (False,True):
                                out = np.empty((17,33),'f4')
                                with nullcontext() if enabled else previous():
                                    entry = stack.enter_context(jit(scaled_projection,compiler=compiler,backend=backend))
                                    call = stack.enter_context(entry.prepare(a,b,factor,out,count,kind=kind))
                                calls.append(call)
                                outputs.append(out)
                            for steps in (0,1,3):
                                count[...] = steps
                                factor[...] = rng.normal(0,.1,shape)
                                for call in calls: call()
                                np.testing.assert_allclose(*outputs,rtol=3e-6,atol=3e-7)
                                expected = np.zeros((17,33),'f8')
                                for i in range(steps):
                                    x = factor.astype('f8') + np.float32(i*.01)
                                    scale = np.exp(x) if kind == 0 else np.tanh(x) if kind == 1 else np.log(np.abs(x)+1)
                                    expected = expected*.5 + (a.astype('f8') @ b.astype('f8')) * scale
                                np.testing.assert_allclose(outputs[1],expected,rtol=.005,atol=5e-6)
                            count[...] = 1
                            factor.flat[:8] = [np.nan,np.inf,-np.inf,0.,-0.,1e-38,-90.,90.]
                            for call in calls: call()
                            np.testing.assert_allclose(*outputs,rtol=3e-6,atol=3e-7,equal_nan=True)

    def test_effects_snapshot_control_and_assertion_prefix(self):
        from aks import KernelAssertionError, bfloat16_dtype
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'effects')
        rng = np.random.default_rng(241212)
        for backend in ('llvm','c'):
            a,b = (rng.normal(0,.1,s).astype(bfloat16_dtype()) for s in ((17,19),(19,33)))
            count,limit,active = np.array(0,'i4'),np.array(-1,'i4'),np.array(True,'?')
            with ExitStack() as stack:
                calls,datasets = [],[]
                for enabled in (False,True):
                    factor,out = np.zeros((17,1),'f4'),np.empty((17,33),'f4')
                    with nullcontext() if enabled else previous():
                        entry = stack.enter_context(jit(snapshot_scaling,compiler=compiler,backend=backend))
                        call = stack.enter_context(entry.prepare(a,b,factor,out,count,limit,active))
                    calls.append(call)
                    datasets.append((factor,out))
                for steps,fail,enabled in ((0,-1,True),(1,-1,True),(3,-1,True),(3,1,True),(3,-1,False)):
                    count[...],limit[...],active[...] = steps,fail,enabled
                    fresh = rng.normal(0,.1,(17,1)).astype('f4')
                    for call,(factor,out) in zip(calls,datasets):
                        factor[...],out[...] = fresh,1234
                        if fail >= 0:
                            with self.assertRaises(KernelAssertionError): call()
                        else: call()
                    for old,new in zip(*datasets): np.testing.assert_allclose(old,new,rtol=3e-6,atol=3e-7)


if __name__ == '__main__':
    unittest.main()
