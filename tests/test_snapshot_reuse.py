"""Repeated checked reads retain masks, status, mutation and region semantics."""
from contextlib import ExitStack
from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, Schedule, input_tensor, kernel, load, load_block, store, store_block
from aks.arm import lower_sve, lower_sme
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter, ArmCEmitter, ArmLLVMEmitter
from aks.source_memory import buffer_input
from aks.atomic_memory import ATOMIC_BOUNDS_STATUS
from test_auto_schedule import TARGET
from test_atomic_memory import host_function
from test_source_memory import invoke_program
from test_region_sme import walk


def pair(a: Buffer, output: Buffer, origin, mask, mode=0):
    first = load(a, origin, mask=mask, other=-3)
    if mode == 1:
        store(a, origin, 7, mask=mask)
    if mode == 2:
        store(output, origin, 7, mask=mask)
    if mode == 5:
        store(a[::-1], 0, 11)
    if mode == 4:
        second = load(a, origin, mask=~mask, other=-3)
    elif mode == 3:
        second = load(a, origin, mask=mask, other=4)
    else:
        second = load(a, origin, mask=mask, other=-3)
    return first, second


def blocks(a: Buffer, b: Buffer, output: Buffer, overwrite=False):
    first = load_block(a, (0, 0), a.shape)
    right = load_block(b, (0, 0), b.shape)
    if overwrite:
        store_block(a, (0, 0), 0, block_shape=a.shape)
    second = load_block(a, (0, 0), a.shape)
    return first @ right, second @ right


def loop_reads(a: Buffer, output: Buffer, count):
    first = load_block(a, (0,), a.shape)
    for i in range(count):
        store(a, i, 7)
    second = load_block(a, (0,), a.shape)
    return first, second


def graph(function=pair, *, mode=0, dtype="f32"):
    a=buffer_input("a", (67,), dtype)
    out=buffer_input("out", (67,), dtype)
    if function is pair:
        return kernel(function).trace(a,out,input_tensor("index",(3,17),"i32"),
            input_tensor("mask",(3,17),"bool"),mode)
    return kernel(function).trace(a,out,input_tensor("count",(),"i32"))


def programs(value, engine="sve"):
    if engine=="scalar":
        from aks.lowering import lower as scalar_lower
        lower=lambda value,schedule,target: scalar_lower(value,schedule)
    else:
        lower=lower_sve if engine=="sve" else lower_sme
    schedule=Schedule(matrix_engine=engine,workspace_reuse=True,
        tile=(1,TARGET.sve_bits//32,1) if engine=="sve" else (16,32,32))
    with patch("aks.snapshot_reuse._signature",return_value=None):
        old=lower(value,schedule,TARGET)
    return old,lower(value,schedule,TARGET)


def reads(program, slot=0):
    return sum(i.op in {"reference_vector_read","reference_read"} and
               i.attrs.get("input")==slot for i in walk(program.body))


class SnapshotProofs(unittest.TestCase):
    def test_same_read_and_disjoint_write_reuse(self):
        for mode in (0,2):
            old,new=programs(graph(mode=mode))
            self.assertLess(reads(new),reads(old))
            self.assertLessEqual(new.workspace_bytes,old.workspace_bytes)
            VectorCEmitter().emit(new)
            from llvmlite import binding
            binding.parse_assembly(VectorLLVMEmitter().emit(new)).verify()

    def test_write_fallback_and_control_barriers(self):
        for value in (graph(mode=1),graph(mode=3),graph(mode=4),graph(mode=5),graph(loop_reads)):
            old,new=programs(value)
            for emitter in (VectorCEmitter,VectorLLVMEmitter):
                self.assertEqual(emitter().emit(old),emitter().emit(new))

    def test_matrix_consumers_keep_sme(self):
        value=kernel(blocks).trace(buffer_input("a",(17,33)),buffer_input("b",(33,19)),
                                   buffer_input("out",(17,19)),False)
        old,new=programs(value,"sme")
        self.assertLess(reads(new),reads(old))
        self.assertTrue(any(i.op=="arm_mopa" for i in walk(new.body)))
        ArmCEmitter().emit(new)
        from llvmlite import binding
        binding.parse_assembly(ArmLLVMEmitter().emit(new)).verify()


@unittest.skipUnless(os.environ.get("AKS_NATIVE_TESTS")=="1","native job required")
class NativeSnapshots(unittest.TestCase):
    def compare(self,value,cases,engine="sve"):
        old,new=programs(value,engine)
        for backend in ("c","llvm"):
            with ExitStack() as stack:
                calls=[stack.enter_context(host_function(p,backend)) for p in (old,new)]
                for p,call in zip((old,new),calls):
                    call.workspace_owner=np.empty((p.workspace_bytes+7)//8,"f8")
                for data in cases:
                    results=[]
                    for p,call in zip((old,new),calls):
                        current={k:v.copy() for k,v in data.items()}
                        status,outputs=invoke_program(call,p.kernel,current)
                        results.append((status,outputs,current))
                    self.assertEqual(results[0][0],results[1][0])
                    for name in data:
                        np.testing.assert_array_equal(results[0][2][name].reshape(-1).view("u1"),
                                                      results[1][2][name].reshape(-1).view("u1"))
                    if not results[0][0]:
                        for a,b in zip(results[0][1],results[1][1]):
                            np.testing.assert_array_equal(a.view("u1"),b.view("u1"))

    def test_masks_errors_and_mutations(self):
        for dtype in ("f32","i32"):
            for mode in range(4):
                value=graph(mode=mode,dtype=dtype)
                cases=[]
                for invalid in (False,True):
                    index=np.arange(51,dtype="i4").reshape(3,17)
                    if invalid:index[2,-1]=67
                    for sparse in (False,True):
                        mask=np.ones(index.shape,bool)
                        if sparse:mask[:,::2]=False
                        a=np.arange(67,dtype="f4" if dtype=="f32" else "i4")
                        if dtype=="f32":
                            a.view("u4")[:8]=[0,0x80000000,1,0x7f800000,0xff800000,0x7fc00123,0x7f800001,0x7f7fffff]
                        cases.append(dict(a=a,out=np.zeros_like(a),index=index,mask=mask))
                self.compare(value,cases)

    def test_different_masks_and_view_writes(self):
        for mode in (4,5):
            value=graph(mode=mode)
            index=np.arange(51,dtype="i4").reshape(3,17)
            mask=np.ones(index.shape,bool);mask[:,::2]=False
            self.compare(value,[dict(a=np.arange(67,dtype="f4"),out=np.zeros(67,"f4"),
                                     index=index,mask=mask)])

    def test_scalar_replay(self):
        for mode in (0,1,2):
            value=graph(mode=mode)
            index=np.arange(51,dtype="i4").reshape(3,17)
            mask=np.ones(index.shape,bool);mask[:,::3]=False
            self.compare(value,[dict(a=np.arange(67,dtype="f4"),out=np.zeros(67,"f4"),
                                     index=index,mask=mask)],"scalar")

    def test_zero_and_repeated_loop(self):
        value=graph(loop_reads)
        self.compare(value,[dict(a=np.arange(67,dtype="f4"),out=np.zeros(67,"f4"),
            count=np.array(n,"i4")) for n in (0,1,3)])

    def test_matrix_replay(self):
        from aks import jit
        from aks.runtime import Compiler
        from pathlib import Path
        rng=np.random.default_rng(261105)
        for backend in ("c","llvm"):
            for overwrite in (False,True):
                with ExitStack() as stack:
                    functions=[]
                    for old in (True,False):
                        compiler=Compiler(cache_dir=Path(os.environ["AKS_CACHE_DIR"])/("old" if old else "new"))
                        fn=stack.enter_context(jit(blocks,compiler=compiler,backend=backend))
                        a=rng.normal(size=(17,33)).astype("f4")
                        b=rng.normal(size=(33,19)).astype("f4")
                        ctx=patch("aks.snapshot_reuse._signature",return_value=None) if old else ExitStack()
                        with ctx:
                            compiled=fn.compile(a,b,np.zeros((17,19),"f4"),overwrite)
                        functions.append(compiled)
                    for _ in range(2):
                        a=rng.normal(size=(17,33)).astype("f4")
                        b=rng.normal(size=(33,19)).astype("f4")
                        results=[]
                        for compiled in functions:
                            current=a.copy()
                            with compiled.prepare(current,b,np.zeros((17,19),"f4"),overwrite) as call:
                                result=call()
                                results.append(tuple(x.copy() for x in result))
                            np.testing.assert_array_equal(current,0 if overwrite else a)
                        for old,new in zip(*results):
                            np.testing.assert_array_equal(old.view("u4"),new.view("u4"))
                        np.testing.assert_allclose(results[1][0],a@b,rtol=5e-5,atol=5e-5)
                        np.testing.assert_allclose(results[1][1],0 if overwrite else a@b,rtol=5e-5,atol=5e-5)
