"""Ordered row reductions across SME column tiles without a matrix temporary."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, plan_composition, plan_schedules
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.sme_row import RowEpilogue
from test_auto_schedule import TARGET, offline_compiler
from test_sme_row import operations


def case(dtype='f32', shape=(17, 129, 33), matrices=True):
    m, n, k = shape
    a, b = input_tensor('a', (m, k), dtype), input_tensor('b', (k, n), dtype)
    dot = a @ b
    bias = input_tensor('bias', (n,))
    value = (dot.cast('f32') if dtype == 'i8' else dot) * .03125 + bias
    positive = (value.abs() + .25)
    total, maximum, minimum = positive.sum(1), value.max(1), value.min(1)
    outputs = (total, maximum, minimum, total.log() + maximum)
    if matrices:
        outputs = (value.tanh(),) + outputs + (positive,)
    kernel = Kernel('streamed_' + dtype, outputs)
    rng = np.random.default_rng(842)
    if dtype == 'i8':
        values = dict(a=rng.integers(-3, 4, a.shape, dtype='i1'),
                      b=rng.integers(-3, 4, b.shape, dtype='i1'))
    else:
        from aks import bfloat16_dtype
        storage = bfloat16_dtype() if dtype == 'bf16' else {'f32':'f4', 'f16':'f2'}[dtype]
        values = dict(a=rng.uniform(-.5, .5, a.shape).astype(storage),
                      b=rng.uniform(-.5, .5, b.shape).astype(storage))
    values['bias'] = rng.uniform(-.2, .2, n).astype('f4')
    return kernel, values


def schedule(dtype, **options):
    return Schedule(matrix_engine='sme', tile=(16, 64, 32), output_layout='strided',
                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict', **options)


def legacy_validate(lowerer):
    if (any(n.op in ('sum', 'max', 'min') for n in lowerer.kernel.nodes)
            and lowerer.dot.shape[1] > lowerer.schedule.tile[1]):
        raise NotImplementedError('complete row must fit the column tile')
    return original_validate(lowerer)


original_validate = RowEpilogue.validate_rows


def composition(kernel, compiler, target, backend, *, legacy=False, matrix=None):
    dtype = next(n.args[0].dtype.value for n in kernel.nodes if n.op == 'matmul')
    with patch.object(RowEpilogue, 'validate_rows', legacy_validate if legacy else original_validate):
        return plan_composition(kernel, compiler=compiler, target=target, workers=2, backend=backend,
            matrix_schedule=matrix or schedule(dtype),
            vector_schedule=Schedule(matrix_engine='sve', tile=(1, 64, 1), output_layout='strided'))


class StreamedReductionTests(unittest.TestCase):
    def test_emitters_and_state_capacity(self):
        import llvmlite.binding as llvm
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            for shape in ((17, 129, 33), (17, 65, 0), (0, 129, 3), (17, 0, 3)):
                kernel, _ = case(dtype, shape)
                for options in ({}, {'tile_order':'column-major', 'tile_group':(2, 2)},
                                {'k_pipeline':True, 'outline_tiles':True}):
                    with self.subTest(dtype=dtype, shape=shape, options=options):
                        program = lower_sme(kernel, schedule(dtype, **options), TARGET)
                        ArmCEmitter().emit(program)
                        llvm.parse_assembly(ArmLLVMEmitter().emit(program)).verify()
                        if shape[0] and shape[1] > 64:
                            ops = [i.op for i in operations(program.body)]
                            self.assertIn('workspace_load', ops)
                            self.assertIn('workspace_store', ops)
                            self.assertIn('arm_horizontal_sum', ops)

    def test_composition_discovery_and_workspace(self):
        compiler = offline_compiler()
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            kernel, _ = case(dtype, matrices=False)
            for backend in ('c', 'llvm'):
                before, after = [composition(kernel, compiler, TARGET, backend, legacy=old)
                                 for old in (True, False)]
                self.assertGreater(len(before.stages), 1)
                self.assertEqual(len(after.stages), 1)
                self.assertFalse(after.intermediate_ids)
                self.assertLess(after.workspace_bytes, before.workspace_bytes)
                discovered = plan_schedules(kernel, compiler=compiler, target=TARGET, backend=backend,
                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                self.assertTrue(any(c.schedule.matrix_engine == 'sme' for c in discovered.configurations))

    def test_dependent_reductions_with_unsafe_traversal_still_use_composition(self):
        a, b = input_tensor('a', (17, 3)), input_tensor('b', (3, 129))
        z = a @ b
        for value in (z - z.max(1, keepdims=True), (z - z.max(1, keepdims=True)).sum(1)):
            with self.assertRaisesRegex(NotImplementedError, 'complete row'):
                lower_sme(Kernel('dependent', value), schedule('f32', tile_order='column-major'), TARGET)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeStreamedReductionTests(unittest.TestCase):
    def test_sum_keeps_order_across_column_tiles(self):
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'streamed-order'
        compiler = Compiler(cache_dir=root / 'cache')
        records = []
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            _, values = case(dtype, (3, 129, 0))
            a, b = input_tensor('a', (3, 0), dtype), input_tensor('b', (0, 129), dtype)
            dot = a @ b
            value = dot.cast('f32') if dtype == 'i8' else dot
            bias = input_tensor('bias', (129,))
            graph = Kernel('ordered_wide', (value + bias).sum(1))
            values['bias'][:] = np.resize(np.array([1e8, 1, -1e8, 3], 'f4'), 129)
            expected = np.float32(0)
            for term in values['bias']: expected = np.float32(expected + term)
            for backend in ('c', 'llvm'):
                exe = compiler.build(graph, backend=backend, schedule=schedule(dtype))
                np.testing.assert_array_equal(exe(**values)[0], np.full(3, expected, 'f4'))
                records.append(dict(dtype=dtype, backend=backend, expected=float(expected)))
        (root / 'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2) + '\n')

    def test_guards_replay_schedules_parallel_and_exports(self):
        from aks import ProgramBundle, export_program
        from aks.group_tuning import _binaries
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'streamed-reduction'
        root.mkdir(parents=True)
        compiler, records = Compiler(cache_dir=root / 'cache'), []
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for backend in ('c', 'llvm'):
                for dtype in ('f32', 'f16', 'bf16', 'i8'):
                    fixtures = [((17, 129, 33), {}), ((17, 65, 0), {}),
                        ((0, 129, 3), {}), ((17, 0, 3), {}),
                        ((33, 257, 65), {'k_pipeline':True, 'outline_tiles':True}),
                        ((33, 129, 33), {'threads':2, 'task_rows':16}),
                        ((33, 129, 33), {'tile_order':'column-major', 'tile_group':(2, 2)})]
                    if dtype != 'f32':
                        fixtures += [((33, 129, 33), {'panel_columns':64}),
                                     ((33, 129, 33), {'panel_rows':32})]
                    for shape, options in fixtures:
                        kernel, values = case(dtype, shape)
                        values = {name: value[..., ::-1] for name, value in values.items()}
                        plan = composition(kernel, compiler, pool.target, backend, matrix=schedule(dtype, **options))
                        self.assertEqual(len(plan.stages), 1)
                        exe = plan.build(compiler, pool=pool)
                        guards = [guarded_empty(node.shape, 'f4') for node in kernel.outputs]
                        outputs = tuple(guard.array[..., ::-1] for guard in guards)
                        workspace = guarded_empty((exe.workspace_bytes,), 'u1')
                        call = exe.prepare(**values, outputs=outputs, workspace=workspace.array,
                                           buffer_checks='native', dispatch='native')
                        for replay in range(2):
                            values['a'][...] = -values['a']
                            workspace.array.fill(0xA5)
                            with np.errstate(all='ignore'):
                                expected = kernel.interpret(**values)
                                actual = call()
                            for output, reference in zip(actual, expected):
                                np.testing.assert_allclose(output, reference, rtol=3e-4, atol=3e-4, equal_nan=True)
                            for guard in guards + [workspace]: guard.check()
                        if shape == (17, 129, 33):
                            bindings = dict(values, **{'out'+str(i): a for i, a in enumerate(outputs)})
                            directory = root / (backend + '-' + dtype + '-program')
                            export_program(call.graph, directory, bindings=bindings)
                            with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                                with ProgramBundle(directory).prepare(bindings, pool=pool) as loaded:
                                    values['bias'][::17] = np.nan
                                    with np.errstate(all='ignore'):
                                        loaded()
                                        expected = kernel.interpret(**values)
                                    for output, reference in zip(outputs, expected):
                                        np.testing.assert_allclose(output, reference, rtol=3e-4, atol=3e-4, equal_nan=True)
                                    for guard in guards + [workspace]: guard.check()
                        records.append(dict(backend=backend, dtype=dtype, shape=shape, options=options,
                            workspace_bytes=exe.workspace_bytes, binaries=_binaries(exe.executable)))
                        (root / 'partial.json').write_text(json.dumps(records, indent=2) + '\n')
        (root / 'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2) + '\n')
