"""Scale-local operand pipelines preserve integer and dequantization order."""

from contextlib import nullcontext
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import CpuTopology, OperatorBundle, Schedule, export_bundle
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.testing import guarded_empty
from test_packed_traversal import target
from test_preparation import matrix


def inputs(kernel, seed=567):
    rng = np.random.default_rng(seed)
    result = {}
    for node in kernel.inputs:
        if node.dtype.value == 'i8':
            value = rng.integers(-8, 9, size=node.shape, dtype='i1')
        else:
            value = (rng.integers(-4, 5, size=node.shape) / 16).astype('f4')
        result[node.attr('name')] = value[..., ::-1]
    return result


class ScaledPipelineTests(unittest.TestCase):
    def test_emission_zero_tail_scales_pairing_and_panels(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for k, block in ((0, 7), (1, 7), (19, 7), (35, 17), (97, 32)):
                kernel = matrix('i8', (lanes + 1, lanes + 3, k), block=(7, 11, block), epilogue=True)
                for paired, tiles in ((False, 4), (True, 2)):
                    base = Schedule(matrix_engine='sme', tile=(lanes, tiles * lanes, 32),
                                    pair_scale_groups=paired)
                    original = lower_sme(kernel, base, target(bits))
                    for unroll, extra in ((1, {}), (4, {'outline_tiles': True}),
                            (8, {'panel_columns': tiles * lanes, 'packed_layout': 'tile-interleaved'})):
                        schedule = replace(base, k_pipeline=True, reduction_unroll=unroll, **extra)
                        program = lower_sme(kernel, schedule, target(bits))
                        self.assertEqual(program.workspace_bytes, original.workspace_bytes)
                        for emitter in (ArmCEmitter, ArmLLVMEmitter):
                            source = emitter().emit(program)
                            self.assertTrue(source)

    def test_panel_storage_ends_at_last_live_word(self):
        from aks.sme_integer import SMEInt8Lowerer
        for k, scale, words in ((0, 64, 0), (1, 64, 1), (65, 64, 17),
                                (67, 17, 19), (191, 48, 48), (321, 64, 81)):
            with self.subTest(k=k, scale=scale):
                graph = matrix('i8', (16, 16, k), block=(16, 16, scale))
                lowerer = SMEInt8Lowerer(graph, Schedule(matrix_engine='sme'), target())
                self.assertEqual(lowerer.groups, words)
                self.assertEqual(lowerer.a_bytes, 16 * words * 4)
                self.assertEqual(lowerer.b_bytes, lowerer.a_bytes)

    def test_load_and_compute_stages_use_checked_pipeline_for_each_scale_slot(self):
        from aks.sme_k_pipeline import pipeline
        from aks.pipeline_dependencies import validate_reordering
        kernel = matrix('i8', (17, 19, 97), block=(7, 11, 32))
        schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32),
                            pair_scale_groups=True, k_pipeline=True, reduction_unroll=4)
        with patch('aks.sme_k_pipeline.pipeline', wraps=pipeline) as transformed, \
                patch('aks.sme_k_pipeline.validate_reordering', wraps=validate_reordering) as checked:
            lower_sme(kernel, schedule, target())
        self.assertEqual([c.kwargs['groups'] for c in transformed.call_args_list], [8, 8, 8, 1])
        self.assertGreater(checked.call_count, 0)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled SME required')
class NativeScaledPipelineTests(unittest.TestCase):
    def test_automatic_selection_and_cache(self):
        from aks import TuningDatabase, tune_auto
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'scaled-pipeline-search'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'kernels')
        kernel = matrix('i8', (31, 47, 79), block=(7, 11, 32))
        values = inputs(kernel)
        for backend in ('c', 'llvm'):
            options = dict(compiler=compiler, backend=backend, reference=kernel.interpret(**values),
                rtol=1e-5, atol=1e-5, environment={'test': 'scaled-pipeline', 'memory': 'default-first-touch'},
                objective='native', rounds=4, repetitions=8, warmups=1, max_candidates=64, max_seconds=600)
            database = TuningDatabase(root / (backend + '.sqlite3'))
            result = tune_auto(kernel, values, database=database, **options)
            result.save(root / (backend + '.json'))
            measured = [r for r in result.report['candidates'] if r['status'] == 'measured']
            self.assertTrue(any(r['configuration']['schedule'].get('k_pipeline') for r in measured))
            self.assertTrue(any(not r['configuration']['schedule'].get('k_pipeline') for r in measured))
            with patch('aks.native_timing.NativeTimer.measure', side_effect=AssertionError('retimed cache hit')):
                cached = tune_auto(kernel, values, database=database, **options)
            self.assertTrue(cached.reused)
            values['a'][...] = -values['a']
            np.testing.assert_allclose(cached.call()[0], kernel.interpret(**values)[0], rtol=1e-5, atol=1e-5)
            print('SCALED_PIPELINE_SELECTION_PASS', backend, result.report['selected'], flush=True)

    def test_order_mutation_guards_and_scale_tails(self):
        compiler = Compiler()
        for backend in ('c', 'llvm'):
            for index, (m, n, k, block) in enumerate(((1, 1, 1, 7), (17, 19, 0, 7),
                    (17, 19, 19, 7), (19, 35, 35, 17), (33, 19, 97, 32))):
                kernel = matrix('i8', (m, n, k), block=(7, 11, block), epilogue=True)
                values = inputs(kernel)
                for paired in (False, True):
                    base = Schedule(matrix_engine='sme', tile=(16, 32 if paired else 64, 32),
                                    pair_scale_groups=paired, output_layout='strided')
                    original = compiler.build(kernel, backend=backend, schedule=base)
                    extra = ({'panel_columns': base.tile[1], 'packed_layout': 'tile-interleaved'}
                             if index == 4 else {'outline_tiles': index == 3})
                    schedule = replace(base, k_pipeline=True, reduction_unroll=4, **extra)
                    executable = compiler.build(kernel, backend=backend, schedule=schedule)
                    guard = guarded_empty((executable.workspace_bytes,), 'u1')
                    output = guarded_empty((m, n * 2), 'f4')
                    out = output.array[:, ::2]
                    call = executable.prepare(**values, outputs=(out,), workspace=guard.array)
                    for replay in range(3):
                        reference = kernel.interpret(**values)[0]
                        exact = original(**values)[0].copy()
                        guard.array.fill(0xA5)
                        output.array.fill(12345)
                        out.fill(np.nan)
                        call()
                        np.testing.assert_array_equal(out.view('u4'), exact.view('u4'))
                        np.testing.assert_allclose(out, reference, rtol=1e-5, atol=1e-5)
                        np.testing.assert_array_equal(output.array[:, 1::2], 12345)
                        guard.check()
                        output.check()
                        values['a'][...] = -values['a']
                        values['sa'][...] *= -.5
                    print('SCALED_PIPELINE_CASE_PASS', backend, m, n, k, block, paired, flush=True)

    def test_shared_preparation_and_compiler_free_deployment(self):
        from aks.scale_words import historical_packing
        compiler = Compiler()
        kernel = matrix('i8', (49, 35, 67), block=(7, 11, 17), epilogue=True)
        values = inputs(kernel)
        with tempfile.TemporaryDirectory() as temporary, \
                NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for historical in (False, True):
                for backend in ('c', 'llvm'):
                    schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32), pair_scale_groups=True,
                        k_pipeline=True, reduction_unroll=4, threads=2, task_rows=21, shared_packing=True)
                    with historical_packing() if historical else nullcontext():
                        executable = compiler.build(kernel, backend=backend, schedule=schedule, pool=pool)
                    call = executable.prepare_launch(**values)
                    call()
                    np.testing.assert_allclose(call.outputs[0], kernel.interpret(**values)[0], rtol=1e-5, atol=1e-5)
                    directory = Path(temporary) / f'{backend}-{historical}'
                    with historical_packing() if historical else nullcontext():
                        export_bundle(executable, directory)
                    with patch('subprocess.run', side_effect=AssertionError('reload compiled')):
                        loaded = OperatorBundle(directory).load(pool=pool).prepare_launch(**values)
                        for _ in range(3):
                            values['a'][...] = -values['a']
                            loaded.outputs[0].fill(np.nan)
                            loaded()
                            np.testing.assert_allclose(loaded.outputs[0], kernel.interpret(**values)[0],
                                                       rtol=1e-5, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
