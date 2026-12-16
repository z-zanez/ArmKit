"""Standalone product-add defaults retain grouping and explicit strict math."""
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, Target, input_tensor, jit, load_function
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.auto_schedule import _default_schedule
from aks.fma_reference import reference_fma
from aks.pointwise_fma import operands
from aks.runtime import Compiler
from aks.testing import guarded_empty
from test_auto_schedule import TARGET, offline_compiler
from test_fma import assert_bits, cases
from test_scan import instructions


def muladd(a, b, c):
    return a*b+c


def commuted(a, b, c):
    return c+a*b


class PointwiseFmaTests(unittest.TestCase):
    def test_scope_and_default_grouping(self):
        x,y,z=(input_tensor(n,(4097,)) for n in ('x','y','z'))
        scalar=input_tensor('alpha',())
        for backend in ('llvm','c'):
            for expr in (x*y+z,z+x*y,x*scalar+y,scalar*x+y,x*.3+y,x*y+.2):
                graph=Kernel('product_add',expr)
                self.assertIsNotNone(operands(graph))
                plan=_default_schedule(graph,compiler=offline_compiler(),target=TARGET,backend=backend)
                self.assertEqual(plan.math_mode,'fast')
                self.assertEqual(plan.vector_loop,'split-full')
                width=4 if len([n for n in graph.inputs if n.shape])==3 else 8
                self.assertEqual(plan.tile,(1,width*16,1))
        for expr in (x+y,x*y,(x+y)*z,x*.3+y*.7,(x*y+z).abs(),(x*y+z).sum(),(x*y+z,x)):
            self.assertIsNone(operands(Kernel('control',expr)))
        for dtype in ('f16','bf16','f64'):
            a=input_tensor('a',(4097,),dtype)
            self.assertIsNone(operands(Kernel('other',a*a+a)))

    def test_vector_widths_and_strict_semantics(self):
        import llvmlite.binding as llvm
        from aks.pointwise_groups import select_schedule
        x,y=(input_tensor(n,(3,4097)) for n in ('x','y'))
        graph=Kernel('scaled_add',x*input_tensor('alpha',())+y)
        for bits in (128,384,512,2048):
            target=replace(TARGET,sve_bits=bits)
            for mode in ('strict','fast'):
                seed=Schedule(matrix_engine='sve',tile=(1,bits//32,1),math_mode=mode)
                plan=select_schedule(graph,seed,target)
                program=lower_sve(graph,plan,target)
                ops=[i.op for i in instructions(program.body)]
                self.assertEqual('arm_fma' in ops,mode=='fast')
                self.assertIn('arm_gather',ops)
                llvm.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
                self.assertTrue(VectorCEmitter().emit(program))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','requires allocated LX2')
class NativePointwiseFmaTests(unittest.TestCase):
    def test_rounding_layouts_aliases_exports_and_guards(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'pointwise-fma'
        root.mkdir(parents=True,exist_ok=True)
        compiler=Compiler(cache_dir=root/'cache')
        for backend in ('llvm','c'):
            for function in (muladd,commuted):
                for shape in ((257,),(3,129)):
                    original=tuple(np.resize(a,shape).astype('f4') for a in cases('f4'))
                    variants=(original,tuple(a[...,::-1] for a in original),
                        tuple(np.repeat(a,2,axis=-1)[...,::2] for a in original),
                        tuple(np.asfortranarray(a) for a in original),
                        (original[0],np.array(.3,'f4'),original[2]))
                    for index,arrays in enumerate(variants):
                        expected=reference_fma(*arrays)
                        saved=[a.copy() for a in arrays]
                        out=guarded_empty(shape,'f4')
                        with jit(function,compiler=compiler,backend=backend) as fn:
                            compiled=fn.compile(*arrays)
                            if compiled.stage_schedules[0].math_mode == 'strict':
                                with np.errstate(all='ignore'):
                                    expected=arrays[0]*arrays[1]+arrays[2]
                            workspace=guarded_empty((compiled.workspace_bytes,),'u1')
                            with compiled.prepare(*arrays,outputs=out.array,workspace=workspace.array) as call:
                                assert_bits(self,call(),expected)
                                out.check();workspace.check()
                                export=root/f'{backend}-{function.__name__}-{len(shape)}-{index}'
                                call.export(export)
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                            with load_function(export) as loaded:
                                assert_bits(self,loaded(*arrays),expected)
                        for a,b in zip(arrays,saved):
                            np.testing.assert_array_equal(a.view('u4'),b.view('u4'))
                    for slot in range(3):
                        arrays=tuple(a.copy() for a in original)
                        with jit(function,compiler=compiler,backend=backend) as fn:
                            assert_bits(self,fn(*arrays,outputs=arrays[slot]),reference_fma(*original))
                    strict=Schedule(matrix_engine='sve',tile=(1,32,1),math_mode='strict')
                    a,b,c=(np.full(shape,v,'f4') for v in (1+2**-13,1-2**-13,-1))
                    with jit(function,compiler=compiler,backend=backend,schedule=strict) as fn:
                        np.testing.assert_array_equal(fn(a,b,c),0)
                    with jit(function,compiler=compiler,backend=backend) as fn:
                        np.testing.assert_array_equal(fn(a,b,c),-2**-26)
                        backing=np.zeros(np.prod(shape)+1,'f4')
                        with self.assertRaisesRegex(ValueError,'overlap'):
                            fn(backing[:-1].reshape(shape),b,c,outputs=backing[1:].reshape(shape))
                        np.testing.assert_array_equal(backing,0)

    def test_parallel_default_and_explicit_strict(self):
        from aks.pool import NativePool
        compiler=Compiler()
        n=1048577
        a,b,c=(np.full(n,v,'f4') for v in (1+2**-13,1-2**-13,-1))
        with NativePool(32,compiler=compiler,placement='single-numa') as pool:
            for backend in ('llvm','c'):
                for schedule in (None,Schedule(matrix_engine='sve',tile=(1,64,1),
                        vector_loop='split-full',threads=32,task_rows=32768,task_policy='static')):
                    with jit(muladd,compiler=compiler,backend=backend,pool=pool,schedule=schedule) as fn:
                        output=fn(a,b,c)
                        np.testing.assert_array_equal(output,-2**-26 if schedule is None else 0)


if __name__=='__main__':
    unittest.main()
