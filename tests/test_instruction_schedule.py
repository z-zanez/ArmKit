"""Dependency, effect, liveness and native checks for general SSA scheduling."""
from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.lowering import Instruction, Value
from instruction_schedule_candidate import schedule_instructions, schedule_window
from aks.register_pressure import acyclic_simd_liveness


def old_order():
    return nullcontext()


def candidate_order():
    from aks.loop_bounds import tighten_loop_bounds
    def scheduled(lowerer, body, setup):
        return schedule_instructions(tighten_loop_bounds(lowerer, body, setup), setup)
    return patch('aks.loop_bounds.tighten_loop_bounds', side_effect=scheduled)


def graph(kind, shape):
    x = input_tensor('x', shape)
    a = (x*.125 + 1).log()
    b = (x*.25 + .5).tanh()
    c = (x*.0625 + .25).exp()
    if kind in ('wide','wide_shared','wide_matrix'):
        source = x
        if kind == 'wide_matrix':
            y = input_tensor('y',(shape[1],32))
            product = x@y
            source = product*product
        terms = [(source*(.125+i*.0078125)+1).sqrt() for i in range(32)]
        value = terms[-1]
        for term in reversed(terms[:-1]):
            value = term + value*.5
        outputs = (value,value*.5) if kind == 'wide_shared' else value
    elif kind == 'algebra':
        terms = [(x*(.125+i*.03125)+1).sqrt() for i in range(8)]
        value = terms[0]
        for term in terms[1:]:
            value = term + value*value*.125
        outputs = value
    elif kind == 'reduce':
        value = a + b*c
        outputs = value.sum(axis=-1)
    elif kind == 'mixed':
        value = a + b*c
        outputs = (value.cast('f16'), value.cast('bf16'))
    elif kind == 'matrix':
        y = input_tensor('y', (shape[1], 32))
        product = x@y
        outputs = (product*product+1).sqrt() + product*.125
    elif kind == 'shared':
        outputs = (a+b*c, a-b*c)
    else:
        outputs = a+(b+c)*(b-c)
    return Kernel('instruction_schedule_'+kind, outputs)


def schedule_for(kind, *, strided=False):
    matrix = kind in ('matrix','wide_matrix')
    return Schedule(matrix_engine='sme' if matrix else 'sve',
                    tile=(16, 32, 32) if matrix else (1, 32, 1),
                    output_layout='strided' if strided else 'contiguous', workspace_reuse=True)


def evaluate(block, supplied=None):
    values, effects = dict(supplied or {}), []
    for ins in block:
        args = [values[value] for value in ins.args]
        if ins.op in ('store', 'effect'):
            effects.append(tuple(args))
        elif ins.op == 'constant':
            values[ins.result] = ins.attrs['value']
        elif ins.op in ('arm_splat', 'arm_splat_i32', 'cast'):
            values[ins.result] = args[0]
        elif ins.op == 'load':
            effects.append(('load', ins.attrs['input']))
            values[ins.result] = float(ins.attrs['input']+1)
        elif ins.op in ('add', 'sub', 'mul'):
            values[ins.result] = {'add':lambda a,b:a+b, 'sub':lambda a,b:a-b,
                                 'mul':lambda a,b:a*b}[ins.op](*args)
        else:
            raise AssertionError(ins.op)
    return effects


class InstructionScheduleTests(unittest.TestCase):
    def fixture(self):
        body, values = [], []
        for i in range(32):
            scalar, vector = Value('c'+str(i), 'i32'), Value('v'+str(i), 'vi32')
            body.extend([Instruction('constant', scalar, attrs={'value':i}),
                         Instruction('arm_splat_i32', vector, (scalar,))])
            values.append(vector)
        result = values[0]
        for i, value in enumerate(values[1:]):
            new = Value('r'+str(i), 'vi32')
            body.append(Instruction('sub', new, (result, value)))
            result = new
        return body, result

    def test_reduces_pressure_without_changing_arguments_or_work(self):
        body, output = self.fixture()
        original = deepcopy(body)
        new = schedule_window(body, (output,))
        self.assertEqual(body, original)
        self.assertEqual({id(i) for i in body}, {id(i) for i in new})
        self.assertLess(acyclic_simd_liveness(new)['simd_values'], acyclic_simd_liveness(body)['simd_values'])
        end = Instruction('store', args=(output,))
        self.assertEqual(evaluate([*body,end]), evaluate([*new,end]))
        self.assertEqual(schedule_window(new, (output,)), new)

    def test_reads_writes_and_unknown_operations_preserve_order(self):
        body, output = self.fixture()
        for i in (2, 8, 16):
            body[i] = Instruction('load', body[i].result, attrs={'input':i})
        end = Instruction('store', args=(output,))
        program = body+[end]+body+[Instruction('effect', args=(output,))]
        new = schedule_instructions(program)
        self.assertEqual(evaluate(program), evaluate(new))
        self.assertEqual([i.op for i in new if i.op in ('store','effect')], ['store','effect'])
        unknown = Instruction('unknown', Value('unknown','vf32'), (output,))
        separated = body+[unknown,end]
        self.assertEqual(schedule_instructions(separated)[-2:], [unknown,end])

    def test_regions_and_preparation_positions_are_not_crossed(self):
        body, output = self.fixture()
        condition = Value('condition', 'bool')
        branch = Instruction('if_values', args=(condition,output,output),
                             attrs={'then_count':len(body),'results':(Value('result','vi32'),)},
                             body=body+deepcopy(body))
        setup = [Instruction('constant', condition, attrs={'value':True})]
        snapshot = deepcopy(setup)
        new = schedule_instructions([branch], setup)
        self.assertEqual(setup, snapshot)
        self.assertEqual(new[0].args, branch.args)
        self.assertEqual(new[0].attrs, branch.attrs)
        self.assertEqual(len(new[0].body), len(branch.body))
        grouped = Instruction('if', args=(condition,), attrs={'math_group':'exp-fast'}, body=body)
        self.assertEqual(schedule_instructions([grouped]), [grouped])

    def test_random_dags_preserve_exact_effects(self):
        rng = np.random.default_rng(171)
        for _ in range(100):
            body, values = [], []
            for i in range(64):
                value = Value('v'+str(i), 'f32')
                if i < 16:
                    body.append(Instruction('constant', value, attrs={'value':float(rng.integers(-4,5))}))
                else:
                    a,b = (values[int(k)] for k in rng.integers(len(values),size=2))
                    body.append(Instruction('add' if i%2 else 'sub', value, (a,b)))
                values.append(value)
            body.append(Instruction('store', args=tuple(values[-4:])))
            self.assertEqual(evaluate(body), evaluate(schedule_instructions(body)))

    def test_low_pressure_region_retains_native_scheduling(self):
        body, _ = self.fixture()
        small = body[:24]
        self.assertEqual(schedule_window(small,tuple(ins.result for ins in small)),small)

    def test_escaping_values_and_malformed_ssa(self):
        body, output = self.fixture()
        escaping = body[1].result
        before = body+[Instruction('store',args=(output,escaping))]
        self.assertEqual(evaluate(before),evaluate(schedule_instructions(before)))
        # Never repair forward references or redefine an SSA value by reordering.
        malformed = [body[-1],*body[:-1]]
        self.assertEqual(schedule_window(malformed,(output,)),malformed)
        self.assertEqual(schedule_window(body+[body[0]],(output,)),body+[body[0]])

    def test_native_lowering_and_workspace_contracts(self):
        from aks.arm import lower_sve, lower_sme
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter, ArmCEmitter, ArmLLVMEmitter
        from aks.transforms import common_subexpressions
        import llvmlite.binding as llvm
        target = Target('aarch64-linux-gnu', features=('sve','sve2','sme','sme-f32f32'), sve_bits=512, sme_bits=512)
        changed = []
        for kind in ('algebra','math','shared','reduce','mixed','matrix','wide','wide_shared','wide_matrix'):
            kernel = common_subexpressions(graph(kind, (3,65)))
            lower = lower_sme if kind in ('matrix','wide_matrix') else lower_sve
            with old_order():
                old = lower(kernel, schedule_for(kind), target)
            with candidate_order():
                new = lower(kernel, schedule_for(kind), target)
            self.assertEqual(old.workspace_bytes,new.workspace_bytes)
            self.assertEqual(old.preparations,new.preparations)
            self.assertEqual(old.setup,new.setup)
            emitter_c, emitter_llvm = (ArmCEmitter, ArmLLVMEmitter) if kind in ('matrix','wide_matrix') else (VectorCEmitter, VectorLLVMEmitter)
            source = emitter_c().emit(new)
            llvm.parse_assembly(emitter_llvm().emit(new)).verify()
            if source != emitter_c().emit(old): changed.append(kind)
        self.assertEqual(set(changed), {'wide','wide_shared','wide_matrix'})


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeInstructionScheduleTests(unittest.TestCase):
    def test_special_values(self):
        from aks.runtime import Compiler
        backend = os.environ.get('AKS_INSTRUCTION_SCHEDULE_BACKEND','llvm')
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'instruction-special'
        compiler = Compiler(cache_dir=root/'cache')
        x = input_tensor('x',(3,65))
        kernels = [Kernel('special_'+kind,(getattr(x,kind)()+x*.125)) for kind in ('exp','log','tanh')]
        values = np.resize(np.array([0.,-0.,np.nan,np.inf,-np.inf,1e-40,-1e-40,1.,-1.,90.,-100.],dtype='f4'),(3,65))
        records = []
        with np.errstate(all='ignore'):
            for kernel in kernels:
                executables = []
                for old in (True,False):
                    with old_order() if old else candidate_order():
                        executables.append(compiler.build(kernel,backend=backend,schedule=schedule_for('math')))
                a,b = (e(x=values)[0] for e in executables)
                np.testing.assert_array_equal(a.view('u4'),b.view('u4'))
                np.testing.assert_allclose(b,kernel.interpret(x=values)[0],rtol=3e-5,atol=1e-6)
                records.append(dict(kind=kernel.name,backend=backend,
                    binaries=[dict(path=str(e.library),sha256=e.metadata['library_sha256']) for e in executables]))
        (root/'report.json').write_text(json.dumps(dict(status='passed',records=records),indent=2)+'\n')

    def test_native_replay_guards_and_exports(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        from aks.bundle import export_bundle, OperatorBundle
        backend = os.environ.get('AKS_INSTRUCTION_SCHEDULE_BACKEND','llvm')
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'instruction-schedule'
        root.mkdir(parents=True,exist_ok=True)
        compiler = Compiler(cache_dir=root/'cache')
        records = []
        kinds = os.environ.get('AKS_INSTRUCTION_SCHEDULE_KINDS','algebra,math,shared,reduce,mixed,matrix,wide,wide_shared,wide_matrix').split(',')
        for kind in kinds:
            for shape in ((3,65),(17,256)):
                kernel, executables = graph(kind,shape), []
                for old in (True,False):
                    with old_order() if old else candidate_order():
                        executables.append(compiler.build(kernel,backend=backend,schedule=schedule_for(kind,strided=True)))
                for layout in ('C','F','negative'):
                    x = np.linspace(-.5,.5,np.prod(shape),dtype='f4').reshape(shape)
                    x = np.asfortranarray(x) if layout == 'F' else x[...,::-1] if layout == 'negative' else x
                    inputs = dict(x=x)
                    if kind in ('matrix','wide_matrix'):
                        inputs['y'] = np.linspace(-.25,.25,shape[1]*32,dtype='f4').reshape(shape[1],32)
                    outputs = [[guarded_empty(n.shape,n.dtype.numpy_name) for n in kernel.outputs] for _ in executables]
                    workspaces = [guarded_empty((e.workspace_bytes,),'u1') for e in executables]
                    calls = [e.prepare(**inputs,outputs=tuple(g.array[...,::-1] for g in group),workspace=w.array)
                             for e,group,w in zip(executables,outputs,workspaces)]
                    witness = (compiler.build(Kernel('witness',tuple(n.args[0] for n in kernel.outputs)),backend=backend,
                               schedule=schedule_for(kind)) if kind == 'mixed' else None)
                    for _ in range(2):
                        x *= -.5
                        actual = [tuple(a.copy() for a in call()) for call in calls]
                        if witness:
                            floating = witness(**inputs)
                            for a,b in zip(floating,witness.kernel.interpret(**inputs)):
                                np.testing.assert_allclose(a,b,rtol=3e-5,atol=2e-6)
                            expected = tuple(a.astype(n.dtype.numpy_name) for a,n in zip(floating,kernel.outputs))
                        else:
                            expected = kernel.interpret(**inputs)
                        for a,b,r in zip(*actual,expected):
                            np.testing.assert_array_equal(a,b)
                            if witness: np.testing.assert_array_equal(b,r)
                            else: np.testing.assert_allclose(b,r,rtol=5e-5,atol=2e-5)
                        for g in (*outputs[0],*outputs[1],*workspaces): g.check()
                    if shape == (3,65) and layout == 'F':
                        directory = root/('export-'+kind)
                        export_bundle(executables[1],directory)
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                            restored = OperatorBundle(directory).load()
                        for a,b in zip(restored(**inputs),calls[0]()): np.testing.assert_array_equal(a,b)
                    records.append(dict(kind=kind,shape=shape,layout=layout,backend=backend,
                        binaries=[dict(path=str(e.library),sha256=e.metadata['library_sha256']) for e in executables],
                        workspace_bytes=[e.workspace_bytes for e in executables]))
                    (root/'partial.json').write_text(json.dumps(records,indent=2)+'\n')
        (root/'report.json').write_text(json.dumps(dict(status='passed',records=records),indent=2)+'\n')
