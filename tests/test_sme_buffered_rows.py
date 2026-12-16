"""Bounded SME producer/SVE normalization consumers with unchanged public API."""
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
from test_auto_schedule import TARGET, offline_compiler
from test_sme_streamed_reduction import schedule


def case(dtype='f32', shape=(33, 129, 17), kind='softmax', extras=True):
    m, n, k = shape
    a, b = input_tensor('a', (m, k), dtype), input_tensor('b', (k, n), dtype)
    bias = input_tensor('bias', (n,))
    dot = a @ b
    z = (dot.cast('f32') if dtype == 'i8' else dot) * .03125 + bias
    if kind == 'softmax':
        maximum = z.max(1, keepdims=True)
        shifted = z - maximum
        exponent = shifted.exp()
        total = exponent.sum(1, keepdims=True)
        outputs = (exponent / total, maximum, total, maximum + total.log())
    elif kind == 'layernorm':
        mean = z.sum(1, keepdims=True) / max(1, n)
        delta = z - mean
        variance = (delta * delta).sum(1, keepdims=True) / max(1, n)
        inverse = 1 / (variance + .00001).sqrt()
        outputs = (delta * inverse, mean, inverse)
    else:
        raise ValueError('unknown case')
    if not extras:
        outputs = outputs[:1]
    elif dtype == 'i8':
        outputs += (dot,)
    kernel = Kernel('buffered_' + dtype + '_' + kind, outputs)
    rng = np.random.default_rng(192)
    if dtype == 'i8':
        values = dict(a=rng.integers(-3, 4, a.shape, dtype='i1'), b=rng.integers(-3, 4, b.shape, dtype='i1'))
    else:
        from aks import bfloat16_dtype
        storage = bfloat16_dtype() if dtype == 'bf16' else {'f32':'f4', 'f16':'f2'}[dtype]
        values = dict(a=rng.uniform(-.5, .5, a.shape).astype(storage), b=rng.uniform(-.5, .5, b.shape).astype(storage))
    values['bias'] = rng.uniform(-.1, .1, n).astype('f4')
    return kernel, values


def composition(kernel, compiler, target, backend, *, legacy=False, matrix=None):
    from contextlib import nullcontext
    dtype = next(n.args[0].dtype.value for n in kernel.nodes if n.op == 'matmul')
    with (patch('aks.sme_buffered_rows.can_buffer_rows', return_value=False) if legacy else nullcontext()):
        return plan_composition(kernel, compiler=compiler, target=target, workers=2, backend=backend,
            matrix_schedule=matrix or schedule(dtype),
            vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))


class BufferedRowTests(unittest.TestCase):
    def test_sources_verify_and_schedules_compose(self):
        import llvmlite.binding as llvm
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            for kind in ('softmax', 'layernorm'):
                kernel, _ = case(dtype, kind=kind)
                variants = [{}, {'tile_group':(1, 2)}, {'outline_tiles':True, 'k_pipeline':True}]
                if dtype != 'f32': variants.append({'panel_rows':32})
                for options in variants:
                    with self.subTest(dtype=dtype, kind=kind, options=options):
                        program = lower_sme(kernel, schedule(dtype, **options), TARGET)
                        ArmCEmitter().emit(program)
                        llvm.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    def test_composition_removes_full_matrix_and_retains_tail_safety(self):
        compiler = offline_compiler()
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            for kind in ('softmax', 'layernorm'):
                kernel, _ = case(dtype, shape=(129, 257, 65), kind=kind, extras=False)
                old, new = [composition(kernel, compiler, TARGET, 'llvm', legacy=x) for x in (True, False)]
                self.assertGreater(len(old.stages), 1)
                self.assertEqual(len(new.stages), 1)
                self.assertFalse(new.intermediate_ids)
                self.assertLess(new.workspace_bytes, old.workspace_bytes)

    def test_unsafe_traversals_keep_explicit_diagnostics(self):
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            kernel, _ = case(dtype)
            options_list = [{'tile_order':'column-major'}, {'tile_order':'column-major', 'tile_group':(2, 2)}]
            if dtype != 'f32': options_list.append({'panel_columns':64})
            for options in options_list:
                with self.assertRaisesRegex(NotImplementedError, 'complete row'):
                    lower_sme(kernel, schedule(dtype, **options), TARGET)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeBufferedRowTests(unittest.TestCase):
    def test_replay_views_guards_parallel_and_export(self):
        from aks import ProgramBundle, export_program
        from aks.group_tuning import _binaries
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'buffered-row'
        root.mkdir(parents=True)
        compiler, records = Compiler(cache_dir=root / 'cache'), []
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for backend in ('c', 'llvm'):
                for dtype in ('f32', 'f16', 'bf16', 'i8'):
                    cases = [((33, 129, 17), 'softmax', {}), ((17, 65, 0), 'layernorm', {}),
                        ((1, 129, 17), 'layernorm', {}), ((0, 129, 3), 'softmax', {}),
                        ((17, 0, 3), 'softmax', {}),
                        ((65, 257, 65), 'layernorm', {'k_pipeline':True, 'outline_tiles':True}),
                        ((65, 129, 33), 'softmax', {'threads':2, 'task_rows':32}),
                        ((33, 129, 33), 'softmax', {'tile_group':(1, 2)})]
                    if dtype != 'f32': cases.append(((33, 129, 33), 'layernorm', {'panel_rows':32}))
                    for shape, kind, options in cases:
                        kernel, values = case(dtype, shape, kind)
                        values = {name: value[..., ::-1] for name, value in values.items()}
                        matrix = schedule(dtype, **options)
                        if shape[0] == 65 and kind == 'layernorm':
                            matrix = replace(matrix, tile=(32, 32, 32))
                        plan = composition(kernel, compiler, pool.target, backend, matrix=matrix)
                        self.assertEqual(len(plan.stages), 1)
                        executable = plan.build(compiler, pool=pool)
                        guards = [guarded_empty(node.shape, node.dtype.numpy_name) for node in kernel.outputs]
                        outputs = tuple(guard.array[..., ::-1] for guard in guards)
                        workspace = guarded_empty((executable.workspace_bytes,), 'u1')
                        call = executable.prepare(**values, outputs=outputs, workspace=workspace.array,
                                                  buffer_checks='native', dispatch='native')
                        def check():
                            with np.errstate(all='ignore'):
                                expected = kernel.interpret(**values)
                            for actual, reference in zip(outputs, expected):
                                if actual.dtype == np.int32: np.testing.assert_array_equal(actual, reference)
                                else: np.testing.assert_allclose(actual, reference, rtol=4e-4, atol=4e-4, equal_nan=True)
                            for guard in guards + [workspace]: guard.check()
                        for replay in range(2):
                            values['a'][...] = -values['a']
                            workspace.array.fill(0xA5)
                            call()
                            check()
                        if shape == (33, 129, 17):
                            bindings = dict(values, **{'out'+str(i): v for i, v in enumerate(outputs)})
                            directory = root / (backend + '-' + dtype + '-program')
                            export_program(call.graph, directory, bindings=bindings)
                            with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                                with ProgramBundle(directory).prepare(bindings, pool=pool) as loaded:
                                    values['bias'][::17] = np.nan
                                    loaded()
                                    check()
                        records.append(dict(backend=backend, dtype=dtype, shape=shape, kind=kind,
                            options=options, workspace_bytes=executable.workspace_bytes,
                            binaries=_binaries(executable.executable)))
                        (root / 'partial.json').write_text(json.dumps(records, indent=2) + '\n')
        (root / 'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2) + '\n')
