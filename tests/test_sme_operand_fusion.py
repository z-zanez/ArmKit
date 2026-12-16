"""Pure operand computations fuse into packing without a matrix temporary."""
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, plan_composition, select
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from test_auto_schedule import TARGET, offline_compiler


def case(shape=(33, 65, 17), side='both', nonlinear=False, normalized=False):
    m, n, k = shape
    a, b = input_tensor('a', (m, k)), input_tensor('b', (k, n))
    x, y = input_tensor('x', (k,)), input_tensor('y', (n,))
    left, right = a, b
    if side in ('left', 'both'):
        left = a + x
        left = left.tanh() if nonlinear else left * .5
    if side in ('right', 'both'):
        right = b + y
        right = select(right > 0, right, right * .125) if nonlinear else right * .75
    value = left @ right
    if normalized:
        z = (value - value.max(1, keepdims=True)).exp()
        value = z / z.sum(1, keepdims=True)
    kernel = Kernel('operand_fusion_'+side, value)
    rng = np.random.default_rng(876)
    values = {t.attr('name'): rng.uniform(-.25, .25, t.shape).astype('f4') for t in kernel.inputs}
    return kernel, values


def config(**options):
    return Schedule(matrix_engine='sme', tile=(16, 64, 32), output_layout='strided', **options)


def plan(kernel, compiler, target, backend, *, previous=False, matrix=None):
    from contextlib import nullcontext
    with (patch('aks.sme_operand_fusion.computed_operand', return_value=False) if previous else nullcontext()):
        return plan_composition(kernel, compiler=compiler, target=target, backend=backend, workers=2,
            matrix_schedule=matrix or config(),
            vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))


class OperandFusionTests(unittest.TestCase):
    def test_folded_input_packs_from_original_strides(self):
        raw = input_tensor('raw', (19, 3, 1, 11))
        right = input_tensor('right', (33, 7))
        kernel = Kernel('folded_input', raw.reshape(19, 33) @ right)
        for backend in ('c', 'llvm'):
            compiler = offline_compiler()
            with patch('aks.sme_operand_fusion.folded_input', return_value=False):
                before = plan(kernel, compiler, TARGET, backend)
            after = plan(kernel, compiler, TARGET, backend)
            self.assertEqual(len(after.stages), 1)
            self.assertEqual(len(before.stages), 2)
            self.assertLess(after.workspace_bytes, before.workspace_bytes)
            stage = after.stages[0]
            program = lower_sme(stage.kernel, stage.schedule, TARGET)
            validate_preparations(program)
            from aks.vector_phases import walk
            ops = {i.op for i in walk(program.setup)}
            self.assertIn('arm_za_write_i32', ops)
            self.assertIn('arm_gather', ops)

    def test_emitters_preparations_and_singleton_tails(self):
        import llvmlite.binding as llvm
        for shape in ((33, 65, 17), (1, 1, 1), (0, 65, 17), (33, 0, 17), (33, 65, 0)):
            for side in ('left', 'right', 'both'):
                kernel, _ = case(shape, side, nonlinear=True)
                for target in (TARGET, replace(TARGET, sve_bits=128)):
                    program = lower_sme(kernel, config(), target)
                    validate_preparations(program)
                    ArmCEmitter().emit(program)
                    llvm.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    def test_composition_and_schedules(self):
        for side in ('left', 'right', 'both'):
            for normalized in (False, True):
                kernel, _ = case(side=side, nonlinear=True, normalized=normalized)
                for options in ({}, {'pack_rhs':True}, {'k_pipeline':True, 'outline_tiles':True},
                                {'threads':2, 'task_rows':16},
                                {'threads':2, 'task_rows':16, 'shared_packing':True}):
                    matrix = config(**options)
                    before = plan(kernel, offline_compiler(), TARGET, 'c', previous=True, matrix=matrix)
                    after = plan(kernel, offline_compiler(), TARGET, 'c', matrix=matrix)
                    self.assertGreater(len(before.stages), 1)
                    self.assertEqual(len(after.stages), 1, (side, normalized, options))
                    self.assertLess(after.workspace_bytes, before.workspace_bytes)

    def test_shared_preparation_emission_preserves_old_sources(self):
        import llvmlite.binding as llvm
        from aks.codegen import CEmitter, LLVMEmitter
        from aks.partition import partition
        from aks.preparation_lowering import lower_preparation_stages, emit_preparation_stage
        for computed in (False, True):
            kernel, _ = case(nonlinear=True)
            if not computed:
                kernel = Kernel('ordinary', input_tensor('a', (33, 17)) @ input_tensor('b', (17, 65)))
            schedule = config(threads=2, task_rows=16, shared_packing=True)
            parts = partition(kernel, schedule)
            programs = tuple(lower_sme(t.kernel, schedule.child_schedule(), TARGET) for t in parts.tasks)
            stages = lower_preparation_stages(parts, programs)
            for stage in stages.producers:
                c = emit_preparation_stage(stage, 'c')
                ir = emit_preparation_stage(stage, 'llvm')
                llvm.parse_assembly(ir).verify()
                if computed:
                    self.assertIn('#include <arm_sve.h>', c)
                else:
                    self.assertEqual(c, '#include <arm_neon.h>\n'+CEmitter().emit(stage.program))
                    self.assertEqual(ir, LLVMEmitter().emit(stage.program))

    def test_nonprivate_and_unsupported_operands_keep_stages(self):
        a, b = input_tensor('a', (33, 17)), input_tensor('b', (17, 65))
        left = a + 1
        for kernel in (Kernel('root', (left@b, left)),
                       Kernel('branch', (left@b, left.sum(1))),
                       Kernel('reduction', (a-a.sum(1, keepdims=True))@b)):
            result = plan(kernel, offline_compiler(), TARGET, 'llvm')
            self.assertGreater(len(result.stages), 1)
        kernel, _ = case()
        result = plan(kernel, offline_compiler(), TARGET, 'llvm', matrix=config(streaming_packing=True, za_pack=True))
        self.assertGreater(len(result.stages), 1)
        result = plan(kernel, offline_compiler(), TARGET, 'llvm',
            matrix=config(threads=2, task_rows=16, shared_packing=True, preparation_splits=2))
        self.assertGreater(len(result.stages), 1)

    def test_view_only_sources_are_unchanged(self):
        from aks.sme_operand_fusion import computed_operand
        a = input_tensor('a', (33, 17))
        self.assertFalse(computed_operand(a))
        self.assertFalse(computed_operand(a.T))
        self.assertFalse(computed_operand(a.sum(1, keepdims=True)))
        self.assertTrue(computed_operand((a+1).tanh()))

    def test_computed_identity_checks_each_binding_and_expression(self):
        from types import SimpleNamespace
        from aks.graph_preparation import _operand_identity
        kernel, values = case(side='left')
        operand = kernel.outputs[0].args[0]
        seen = {}
        def identity(node, arrays):
            program = SimpleNamespace(kernel=Kernel('identity', node))
            region = SimpleNamespace(operand=node, layout=(('kind', 'computed-vector'),), size=128)
            return _operand_identity(region, program,
                tuple(arrays[n.attr('name')] for n in program.kernel.inputs), seen)
        original = identity(operand, values)
        self.assertEqual(original, identity(operand, values))
        for name in ('a', 'x'):
            self.assertNotEqual(original, identity(operand, dict(values, **{name: values[name].copy()})))
            self.assertNotEqual(original, identity(operand, dict(values, **{name: values[name][...,::-1]})))
        self.assertNotEqual(original, identity(operand+1, values))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled SME execution required')
class NativeOperandFusionTests(unittest.TestCase):
    def test_replay_views_parallel_shared_and_export(self):
        from aks import ProgramBundle, export_program
        from aks.group_tuning import _binaries
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        backend = os.environ['AKS_OPERAND_FUSION_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'operand-fusion'
        root.mkdir(parents=True)
        compiler, records = Compiler(), []
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for side in ('left', 'right', 'both'):
                variants = [((33,65,17), {}), ((1,1,1), {}), ((33,65,0), {}),
                    ((0,65,17), {}), ((33,0,17), {}),
                    ((33,65,17), {'pack_rhs':True}),
                    ((33,65,17), {'k_pipeline':True, 'outline_tiles':True}),
                    ((65,65,17), {'threads':2, 'task_rows':32}),
                    ((65,65,17), {'threads':2, 'task_rows':32, 'shared_packing':True})]
                for index, (shape, options) in enumerate(variants):
                    if os.environ.get('AKS_OPERAND_FUSION_SUPPLEMENT') == '1' and side == 'left' and index < 8:
                        continue
                    kernel, values = case(shape, side, nonlinear=True, normalized=index == 6)
                    values = {name:value[...,::-1] for name,value in values.items()}
                    selected = plan(kernel, compiler, pool.target, backend, matrix=config(**options))
                    self.assertEqual(len(selected.stages), 1)
                    executable = selected.build(compiler, pool=pool)
                    guards = [guarded_empty(node.shape, node.dtype.numpy_name) for node in kernel.outputs]
                    outputs = tuple(g.array[...,::-1] for g in guards)
                    workspace = guarded_empty((executable.workspace_bytes,), 'u1')
                    call = executable.prepare(**values, outputs=outputs, workspace=workspace.array,
                                              buffer_checks='native', dispatch='native')
                    def check():
                        with np.errstate(all='ignore'):
                            expected = kernel.interpret(**values)
                        for actual, reference in zip(outputs, expected):
                            np.testing.assert_allclose(actual, reference, rtol=4e-4, atol=4e-4, equal_nan=True)
                        for guard in guards+[workspace]:
                            guard.check()
                    for _ in range(2):
                        values['a'][...] = -values['a']
                        workspace.array.fill(0xA5)
                        call()
                        check()
                    if index in (0, 8):
                        bindings = dict(values, **{'out'+str(i):v for i,v in enumerate(outputs)})
                        directory = export_program(call.graph, root/(side+'-'+str(index)+'-program'), bindings=bindings)
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                            with ProgramBundle(directory).prepare(bindings, pool=pool) as loaded:
                                values['a'][...,::11] = np.nan
                                loaded()
                                check()
                    records.append(dict(backend=backend, side=side, shape=shape, options=options,
                        workspace_bytes=executable.workspace_bytes, binaries=_binaries(executable.executable)))
                    (root/'partial.json').write_text(json.dumps(records, indent=2)+'\n')
        (root/'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2)+'\n')

    def test_graph_sharing_writer_epochs_and_export(self):
        from aks import ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        backend = os.environ['AKS_OPERAND_FUSION_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'operand-graph'
        root.mkdir(parents=True)
        kernel, values = case(side='both', nonlinear=True)
        values = {name: value[...,::-1] for name, value in values.items()}
        compiler = Compiler()
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            executable = compiler.build(kernel, schedule=config(), backend=backend, target=pool.target)
            initial = tuple(executable.prepare(**values) for _ in range(2))
            writer = compiler.build(Kernel('update_bias', input_tensor('x', values['x'].shape)+.125),
                schedule=Schedule(matrix_engine='sve', tile=(1,32,1), output_layout='strided'),
                backend=backend, target=pool.target).prepare(x=values['x'], outputs=(values['x'],))
            later = tuple(executable.prepare(**values) for _ in range(2))
            graph = pool.prepare_graph((*initial, writer, *later), policy='ready',
                buffer_checks='native', dispatch='native')
            layout = graph.inspect_preparations()
            self.assertGreater(layout.saved_preparation_executions, 0)
            self.assertTrue(any(g['epoch'] == (2,) for g in layout.to_dict()['groups']))
            optimized = layout.prepare(buffer_checks='native', dispatch='native')
            def check(call):
                before = kernel.interpret(**values)[0]
                call()
                after = kernel.interpret(**values)[0]
                for items, expected in ((initial, before), (later, after)):
                    for item in items:
                        np.testing.assert_allclose(item.outputs[0], expected, rtol=4e-4, atol=4e-4)
            check(optimized)
            check(optimized)
            bindings = dict(values)
            for i, call in enumerate((*initial, *later)):
                bindings['result'+str(i)] = call.outputs[0]
            directory = export_program(optimized, root/'program', bindings=bindings)
            with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                with ProgramBundle(directory).prepare(bindings, pool=pool) as loaded:
                    values['a'][...] *= -.5
                    check(loaded)
            (root/'report.json').write_text(json.dumps(dict(status='passed', backend=backend,
                plan=layout.to_dict(), compiler_free_replay=True), indent=2)+'\n')
