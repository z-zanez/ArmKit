"""Native control-flow and snapshot semantics for physical FP32 producers."""
from contextlib import ExitStack, nullcontext
import ctypes
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Buffer, Schedule, jit, load_block, store_block
from aks.runtime import Compiler
from aks.testing import guarded_copy, guarded_empty
from aks import fp32_operand
from test_fp32_operand import graph


def source(a: Buffer, w: Buffer, output: Buffer, count, limit, enabled):
    if enabled:
        for i in range(count):
            assert count <= limit, 'operand snapshot'
            saved = load_block(a, (0, 0), a.shape)
            weight = load_block(w, (0, 0), w.shape)
            store_block(a, (0, 0), saved * 0)
            store_block(output, (0, 0), (saved.T * .25 + .1).exp() @ weight)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled LX2 required')
class NativeTests(unittest.TestCase):
    def test_while_conditional_and_rounding(self):
        rng = np.random.default_rng(3131)
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'controls')
        libc = ctypes.CDLL(None)
        libc.fegetround.restype = ctypes.c_int
        libc.fesetround.argtypes = [ctypes.c_int]
        for backend in ('c', 'llvm'):
            for control, kind in (('while', 'affine'), ('conditional', 'exp')):
                kernel = graph(kind=kind, control=control)
                data = {name: guarded_copy(rng.normal(0,.04,shape).astype('f4'))
                        for name,shape in (('x',(17,33)),('w',(17,17)),('bias',(33,1)))}
                count = np.array(3,'i4')
                programs, selected = [], []
                for active in (False,True):
                    original = fp32_operand.eligible
                    def track(*args):
                        answer = original(*args)
                        if answer: selected.append(args[1].shape)
                        return answer
                    with nullcontext() if active else patch.object(fp32_operand,'prepare',return_value=None), patch.object(fp32_operand,'eligible',track):
                        programs.append(compiler.build(kernel,backend=backend,
                            schedule=Schedule(matrix_engine='sme',workspace_reuse=True,state_rotation=True)))
                self.assertTrue(selected)
                outputs = [guarded_empty((17,33),'f4') for _ in programs]
                work = [guarded_empty((p.workspace_bytes,),'u1') for p in programs]
                calls = [p.prepare(**{n:a.array for n,a in data.items()},count=count,
                                   outputs=(o.array,),workspace=s.array)
                         for p,o,s in zip(programs,outputs,work)]
                for trips in (-1,0,1,3):
                    count[...] = trips
                    for a in data.values(): a.array[...] = rng.normal(0,.04,a.array.shape)
                    for call in calls: call()
                    expected = kernel.interpret(**{n:a.array for n,a in data.items()},count=count)[0]
                    np.testing.assert_allclose(outputs[1].array,expected,rtol=3e-5,atol=3e-6)
                    np.testing.assert_array_equal(outputs[0].array.view('u4'),outputs[1].array.view('u4'))
                    for a in (*data.values(),*outputs,*work): a.check()
                prior = libc.fegetround()
                try:
                    for mode in (0,0x400000,0x800000,0xc00000):
                        self.assertEqual(libc.fesetround(mode),0)
                        for call in calls:
                            call()
                            self.assertEqual(libc.fegetround(),mode)
                        np.testing.assert_array_equal(outputs[0].array.view('u4'),outputs[1].array.view('u4'))
                finally:
                    libc.fesetround(prior)

    def test_source_public_writes_assertions_and_fresh_inputs(self):
        rng = np.random.default_rng(3132)
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'source')
        for backend in ('c','llvm'):
            with ExitStack() as stack:
                count,limit,enabled = np.array(1,'i4'),np.array(3,'i4'),np.array(True,'?')
                calls,buffers,selected = [],[],[]
                for active in (False,True):
                    a,w,out = (guarded_empty(s,'f4') for s in ((17,33),(17,17),(33,17)))
                    entry = stack.enter_context(jit(source,compiler=compiler,backend=backend,
                        schedule=Schedule(matrix_engine='sme',workspace_reuse=True,state_rotation=True)))
                    original = fp32_operand.eligible
                    def track(*args):
                        answer = original(*args)
                        if answer: selected.append(args[1].shape)
                        return answer
                    with nullcontext() if active else patch.object(fp32_operand,'prepare',return_value=None), patch.object(fp32_operand,'eligible',track):
                        compiled = entry.compile(a.array,w.array,out.array,count,limit,enabled)
                    workspace = guarded_empty((compiled.workspace_bytes,),'u1')
                    calls.append(stack.enter_context(compiled.prepare(a.array,w.array,out.array,
                        count,limit,enabled,workspace=workspace.array)))
                    buffers.append((a,w,out,workspace))
                self.assertTrue(selected)
                for active,trips,bound in ((True,1,3),(True,3,3),(True,0,3),(True,3,2),(False,3,3)):
                    count[...],limit[...],enabled[...] = trips,bound,active
                    originals = [rng.normal(0,.03,a.array.shape).astype('f4') for a in buffers[0][:3]]
                    for call,group in zip(calls,buffers):
                        for a,initial in zip(group,originals): a.array[...] = initial
                        if active and trips>bound:
                            with self.assertRaises(Exception): call()
                        else: call()
                        for guard in group: guard.check()
                    for a,b in zip(buffers[0][:3],buffers[1][:3]):
                        np.testing.assert_array_equal(a.array.view('u4'),b.array.view('u4'))
                    if not active or trips<=0 or trips>bound:
                        for a,initial in zip(buffers[1],originals): np.testing.assert_array_equal(a.array,initial)
                    else:
                        left = originals[0].T.astype('f8') if trips==1 else np.zeros((33,17))
                        expected = np.exp(left*.25+.1)@originals[1].astype('f8')
                        np.testing.assert_allclose(buffers[1][2].array,expected,rtol=3e-5,atol=3e-6)


if __name__=='__main__': unittest.main()
