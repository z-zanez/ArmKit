"""Nested immutable preparation: proofs and scheduled independent recurrences."""
from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Buffer, CpuTopology, Kernel, bfloat16_dtype, input_tensor, jit, kernel, load, load_block, program_id, store_block
from aks.grid_context import grid_scope
from aks.grid_shared_launch import compile_shared_grid
from aks.grid_shared_packing import lower
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.source_memory import buffer_input
from aks.testing import guarded_copy, guarded_empty
from aks import grid_shared_packing as candidate

def nested_projection(x: Buffer, weights: Buffer, output: Buffer, steps, parts=2, dependent=False, mode='plain'):
    head, first = program_id(1), program_id(0)*32
    width = x.shape[2]
    if mode == 'bad-root':
        unused = load(weights, 32*4*17*17)
    for part in range(parts):
        start = first + part*16
        value = load_block(x, (head,start,0), (1,16,width)).reshape(16,width)
        for step in range(steps):
            if mode == 'bad-loop':
                unused = load(weights, 32*4*17*17)
            index = step
            if dependent:
                index = step+part
            weight = load_block(weights, (head,index,0,0), (1,1,width,width)).reshape(width,width)
            if mode == 'cast':
                weight = weight.cast('bf16')
            if mode == 'arithmetic':
                weight = weight * 2.
            if mode == 'mutable':
                store_block(weights, (head,index,0,0), weight.reshape(1,1,width,width))
            value = value.cast(weight.dtype) @ weight
        store_block(output, (head,start,0), value.reshape(1,16,width))

class NestedReadProofTests(unittest.TestCase):
    def trace(self, dependent=False, parts=2, alias=False, mode='plain'):
        x = buffer_input('x',(32,67,17),'f32')
        with grid_scope((3,32)):
            return kernel(nested_projection).trace(x,
                buffer_input('weights',(32,4,17,17),'f32'),
                x if alias else buffer_input('output',(32,67,17),'f32'),
                3,parts,dependent,mode)

    def test_nested_read_selected_only_without_outer_dependence(self):
        selected = candidate.plan(self.trace(),(3,32),floating=True)
        self.assertEqual(len(selected),1)
        self.assertFalse(candidate.plan(self.trace(dependent=True),(3,32),floating=True))

    def test_mutable_source_not_speculated(self):
        self.assertFalse(candidate.plan(self.trace(alias=True),(3,32),floating=True))

    def test_serialized_scope_stays_identical(self):
        graph = self.trace()
        before = candidate.plan(graph,(3,32),floating=True)
        after = candidate.plan(Kernel.from_json(graph.to_json()),(3,32),floating=True)
        self.assertEqual([(r.scope,Kernel('value',r.value).digest,r.grid) for r in before],
                         [(r.scope,Kernel('value',r.value).digest,r.grid) for r in after])

    def test_speculative_failures_float_operations_and_mutations_decline(self):
        for mode in ('bad-root','bad-loop','cast','arithmetic','mutable'):
            with self.subTest(mode=mode):
                self.assertFalse(candidate.plan(self.trace(mode=mode),(3,32),floating=True))

    def test_unknown_and_empty_enclosing_domains_decline(self):
        for parts in (0,-1,input_tensor('parts',(),'i32')):
            with self.subTest(parts=parts):
                self.assertFalse(bool(candidate.plan(self.trace(parts=parts),(3,32),floating=True)))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm execution')
class NestedReadNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'cache')
        cls.pool = NativePool(4,cpus=CpuTopology.host().select(4,policy='single-numa'),compiler=cls.compiler)
    @classmethod
    def tearDownClass(cls):
        cls.pool.close()

    def test_backends_types_tails_replay_workspace_and_alias(self):
        rng = np.random.default_rng(20261102)
        for backend in ('c','llvm'):
            for dtype in ('f32','bf16'):
                with self.subTest(backend=backend,dtype=dtype), ExitStack() as scope:
                    storage = 'f4' if dtype=='f32' else bfloat16_dtype()
                    x = guarded_copy(rng.normal(0,.3,(32,67,17)).astype('f4'))
                    w = guarded_copy(rng.normal(0,.1,(32,3,17,17)).astype(storage))
                    out = guarded_empty(x.array.shape,'f4')
                    args = (x.array,w.array,out.array,3)
                    fn = scope.enter_context(jit(nested_projection,compiler=self.compiler,pool=self.pool,backend=backend))
                    ordinary = replace(fn[(3,32)].compile(*args),_shared=None)
                    plan = lower(ordinary.kernel,ordinary.core.schedule,self.pool.target,ordinary.grid,domain_workers=4)
                    self.assertIsNotNone(plan)
                    self.assertEqual(len(plan.reads),1)
                    compiled = compile_shared_grid(ordinary,_plan=plan)
                    scratch = guarded_empty(compiled.workspace_bytes+4,'u1')
                    baseline = scope.enter_context(ordinary.prepare(*args))
                    call = scope.enter_context(compiled.prepare(*args,workspace=scratch.array[4:]))
                    for _ in range(2):
                        baseline(); expected=out.array.copy(); out.array.fill(np.nan)
                        call()
                        np.testing.assert_array_equal(out.array.view('u4'),expected.view('u4'))
                        reference = x.array.copy()
                        for step in range(3):
                            operand = reference.astype(storage).astype('f8')
                            reference = (operand @ w.array[:,step].astype('f8')).astype('f4')
                        np.testing.assert_allclose(out.array,reference,atol=2e-6,rtol=2e-5)
                        x.array[...] *= -.5
                        w.array[...] = -w.array
                    for guard in (x,w,out,scratch): guard.check()
                    with self.assertRaises(ValueError):
                        compiled.prepare(x.array,w.array,x.array,3)

if __name__=='__main__': unittest.main()
