"""Blocked traversal preserves fused FP32 packing and mutable input strides."""
from contextlib import nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, plan_composition
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from test_auto_schedule import TARGET, offline_compiler


def case(shape=(9,257,1024), nonlinear=True, count=1):
    m,n,k = shape
    b,y = input_tensor('b',(k,n)),input_tensor('y',(n,))
    value = (b+y).tanh() if nonlinear else (b+y)*.75
    kernel = Kernel('operand_traversal',tuple(input_tensor('a'+str(i),(m,k))@value for i in range(count)))
    rng = np.random.default_rng(601)
    values = {node.attr('name'):rng.uniform(-.2,.2,node.shape).astype('f4') for node in kernel.inputs}
    return kernel,values


def schedule(**options):
    return Schedule(matrix_engine='sme',tile=(16,64,32),output_layout='strided',**options)


def legacy(enabled):
    if not enabled:
        return nullcontext()
    from aks.sme_operand_fusion import _pack_expression_linear
    return patch('aks.sme_operand_fusion.pack_expression',_pack_expression_linear)


def make_plan(kernel,compiler,target,backend,previous=False,**options):
    with legacy(previous):
        return plan_composition(kernel,compiler=compiler,target=target,backend=backend,workers=2,
            matrix_schedule=schedule(**options),
            vector_schedule=Schedule(matrix_engine='sve',tile=(1,32,1),output_layout='strided'))


def compile_plan(plan,compiler,pool,previous=False):
    with legacy(previous):
        return plan.build(compiler,pool=pool)


def marked(program):
    def visit(block):
        return sum(ins.attrs.get('packing_traversal')=='blocked' for ins in block)+sum(visit(ins.body) for ins in block)
    return visit(program.setup)+visit(program.body)


class OperandTraversalTests(unittest.TestCase):
    def test_eligible_sources_and_unchanged_layout(self):
        import llvmlite.binding as llvm
        kernel,_ = case()
        for bits in (128,256,384,512):
            target = replace(TARGET,sve_bits=bits)
            for options in ({},{'pack_rhs':True},{'k_pipeline':True,'outline_tiles':True}):
                with legacy(True):
                    old = lower_sme(kernel,schedule(**options),target)
                new = lower_sme(kernel,schedule(**options),target)
                expected = int(not options.get('pack_rhs') or 64>=8*(bits//32))
                self.assertEqual(marked(new),expected)
                self.assertEqual(new.workspace_bytes,old.workspace_bytes)
                self.assertEqual([(p.buffer,p.size,p.layout) for p in new.preparations],
                                 [(p.buffer,p.size,p.layout) for p in old.preparations])
                validate_preparations(new)
                ArmCEmitter().emit(new)
                llvm.parse_assembly(ArmLLVMEmitter().emit(new)).verify()

    def test_small_and_view_only_sources_are_identical(self):
        for shape in ((9,33,17),(9,257,129),(17,1024,513),(1,1,1),(0,257,129),(9,257,0)):
            kernel,_ = case(shape)
            with legacy(True): old = lower_sme(kernel,schedule(),TARGET)
            new = lower_sme(kernel,schedule(),TARGET)
            self.assertEqual(ArmCEmitter().emit(new),ArmCEmitter().emit(old))
            self.assertEqual(ArmLLVMEmitter().emit(new),ArmLLVMEmitter().emit(old))
        b = input_tensor('b',(129,257))
        kernel = Kernel('view',input_tensor('a',(9,129))@b)
        with legacy(True): old = lower_sme(kernel,schedule(),TARGET)
        self.assertEqual(ArmCEmitter().emit(lower_sme(kernel,schedule(),TARGET)),ArmCEmitter().emit(old))

    def test_full_shape_view_guard_and_panel_tail(self):
        from aks.sme_operand_fusion import packing_block
        a = input_tensor('a',(1024,257))
        b = input_tensor('b',(257,1024))
        y = input_tensor('y',(257,))
        transposed = b.T
        value = (a+transposed+y).tanh()
        width,views = packing_block(value,1,0,16)
        self.assertEqual(width,64)
        self.assertEqual(set(views),{a,transposed})
        self.assertEqual(packing_block(value,1,64,16),(0,()))
        self.assertEqual(packing_block(value,1,128,12)[0],48)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','scheduled SME execution required')
class NativeOperandTraversalTests(unittest.TestCase):
    def test_stride_rebind_exact_outputs_guards_and_export(self):
        from aks import ProgramBundle,export_program
        from aks.group_tuning import _binaries
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        backend = os.environ['AKS_TRAVERSAL_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'operand-traversal'
        root.mkdir(parents=True)
        compiler,records = Compiler(),[]
        variants = [((9,257,1024),{}),((17,513,1024),{'k_pipeline':True,'outline_tiles':True}),
                    ((65,257,1024),{'threads':2,'task_rows':32,'shared_packing':True}),
                    ((9,129,1024),{'pack_rhs':True})]
        with NativePool(2,compiler=compiler,placement='single-numa') as pool:
            for index,(shape,options) in enumerate(variants):
                kernel,initial = case(shape)
                plans = [make_plan(kernel,compiler,pool.target,backend,previous=old,**options) for old in (True,False)]
                executables = [compile_plan(p,compiler,pool,old) for p,old in zip(plans,(True,False))]
                self.assertEqual(executables[0].workspace_bytes,executables[1].workspace_bytes)
                for layout in ('F','C','negative'):
                    values = dict(initial,b=np.array(initial['b'],order='F' if layout!='C' else 'C'))
                    if layout=='negative': values['b']=values['b'][::-1,::-1]
                    guards = [guarded_empty(kernel.outputs[0].shape,'f4') for _ in executables]
                    workspaces = [guarded_empty((e.workspace_bytes,),'u1') for e in executables]
                    calls = [e.prepare(**values,outputs=(g.array[:,::-1],),workspace=w.array,
                        buffer_checks='native',dispatch='native') for e,g,w in zip(executables,guards,workspaces)]
                    for _ in range(2):
                        values['y'][...] *= -.5
                        for w in workspaces:w.array.fill(0xA5)
                        actual = [c()[0].copy() for c in calls]
                        np.testing.assert_array_equal(actual[0],actual[1])
                        np.testing.assert_allclose(actual[1],kernel.interpret(**values)[0],rtol=5e-4,atol=5e-4)
                        for g in (*guards,*workspaces):g.check()
                    if index==0 and layout=='F':
                        bindings=dict(values,out=guards[1].array[:,::-1])
                        directory=export_program(calls[1].graph,root/'export',bindings=bindings)
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                            with ProgramBundle(directory).prepare(bindings,pool=pool) as loaded:
                                values['y'][...] *= -.5
                                loaded()
                                np.testing.assert_array_equal(bindings['out'],calls[0]()[0])
                    records.append(dict(shape=shape,layout=layout,options=options,backend=backend,
                        binaries=[_binaries(e.executable) for e in executables],workspace_bytes=executables[1].workspace_bytes))
                    (root/'partial.json').write_text(json.dumps(records,indent=2)+'\n')
        (root/'report.json').write_text(json.dumps(dict(status='passed',records=records),indent=2)+'\n')
