from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (Kernel, Schedule, Target, TuningConfig, TuningDatabase,
                 PreflightPolicy, fp32_gemm_candidates, packed_gemm_candidates,
                 input_tensor, load_tuning_report, restore_tuning, tune, tune_cached)
from aks.runtime import CompilationEstimate
from aks.tuning import _buffers, _poison, _validate
import test_tuning as fixtures
from test_output_layout import destination


class LayoutTuningTests(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.TuningTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.f.configs = (self.f.configs[0], *(
            TuningConfig(replace(c.schedule, output_layout='strided'), c.backend)
            for c in self.f.configs[1:]))

    def options(self, **kwargs):
        result = dict(compiler=self.f.compiler, reference=(self.f.x * 2,),
                      rtol=0, atol=0, target=self.f.target,
                      environment={'memory': 'test-stub'})
        result.update(kwargs)
        return result

    def test_strided_candidates_use_original_storage_and_preserve_guards(self):
        for mode in ('reverse', 'padded'):
            with self.subTest(mode=mode):
                storage, out, touched = destination((8,), 'f4', mode)
                self.f.builds.clear()
                result = self.f.run_tune(outputs=(out,))
                self.assertEqual(result.report['candidates'][0]['status'], 'unsupported')
                self.assertIn('output_layout=strided', result.report['candidates'][0]['reason'])
                self.assertEqual(len(self.f.builds), 2)
                self.assertIs(result.call()[0], out)
                np.testing.assert_array_equal(out, self.f.x * 2)
                np.testing.assert_array_equal(storage[~touched], 93)
                self.assertEqual(result.report['context']['outputs'][0]['strides'], list(out.strides))

    def test_layout_rejection_precedes_preflight_and_build(self):
        inspected = []
        def inspect(kernel, *, schedule, **kwargs):
            inspected.append(schedule)
            return CompilationEstimate(0, 10, 1, 1, ('0' * 64,))
        self.f.compiler.inspect = inspect
        out = destination((8,), 'f4', 'padded')[1]
        result = self.f.run_tune(outputs=(out,), preflight=PreflightPolicy())
        self.assertEqual(len(inspected), 2)
        self.assertFalse(result.report['candidates'][0]['build_attempted'])
        path = Path(self.f.temp.name) / 'preflight.json'
        result.save(path)
        self.assertEqual(load_tuning_report(path), result.report)

    def test_all_incompatible_candidates_fail_without_build_or_write(self):
        self.f.configs = (self.f.configs[0],)
        storage, out, _ = destination((8,), 'f4', 'padded')
        with self.assertRaisesRegex(RuntimeError, 'noncontiguous outputs'):
            self.f.run_tune(outputs=(out,))
        self.assertFalse(self.f.builds)
        np.testing.assert_array_equal(storage, 93)

    def test_contiguous_destination_keeps_both_abis_eligible(self):
        result = self.f.run_tune(outputs=(np.empty(8, 'f4'),))
        self.assertTrue(all(r['status'] == 'measured' for r in result.report['candidates']))

    def test_invalid_layouts_and_aliases_fail_before_compile(self):
        base = np.zeros(32, 'f4')
        readonly = base[:8].copy()
        readonly.flags.writeable = False
        arrays = (np.lib.stride_tricks.as_strided(base, (8,), (0,)),
                  np.lib.stride_tricks.as_strided(base, (8,), (2,)), readonly,
                  self.f.x[::-1])
        for out in arrays:
            with self.subTest(strides=out.strides), self.assertRaises(ValueError):
                self.f.run_tune(outputs=(out,))
        self.assertFalse(self.f.builds)

    def test_transposed_multioutputs_and_integer_poisoning(self):
        values = np.arange(15, dtype='i4').reshape(3, 5)
        x = input_tensor('x', values.shape, 'i32')
        kernel = Kernel('two_outputs', (x + 1, x * 2))
        views = [destination(values.shape, 'i4', mode) for mode in ('transpose', 'reverse')]
        outputs, refs = tuple(v[1] for v in views), (values + 1, values * 2)
        _buffers(kernel, {'x': values}, outputs, refs)
        _poison(outputs, refs)
        for out, ref in zip(outputs, refs):
            self.assertTrue(np.all(out != ref))
            out[...] = ref
        _validate(outputs, refs, 0, 0)
        for storage, _, touched in views:
            np.testing.assert_array_equal(storage[~touched], 93)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            _buffers(kernel, {'x': values}, (outputs[0], outputs[0]), refs)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            _buffers(kernel, {'x': values}, outputs, (outputs[0], refs[1]))

    def test_restore_uses_fresh_buffers_without_retiming_and_rejects_new_strides(self):
        out = destination((8,), 'f4', 'padded')[1]
        result = self.f.run_tune(outputs=(out,))
        path = Path(self.f.temp.name) / 'selection.json'
        result.save(path)
        self.f.x = self.f.x.copy() + 3
        fresh = destination((8,), 'f4', 'padded')[1]
        self.f.builds.clear()
        with patch('aks.tuning.time.perf_counter_ns', side_effect=AssertionError('no retiming')):
            restored = restore_tuning(path, self.f.kernel, {'x': self.f.x}, self.f.configs,
                                     **self.options(outputs=(fresh,)))
        self.assertTrue(restored.reused)
        self.assertEqual(self.f.builds, [result.configuration.schedule])
        np.testing.assert_array_equal(fresh, self.f.x * 2)
        self.f.builds.clear()
        for mode in ('plain', 'reverse'):
            with self.assertRaisesRegex(ValueError, 'context mismatch'):
                restore_tuning(path, self.f.kernel, {'x': self.f.x}, self.f.configs,
                               **self.options(outputs=(destination((8,), 'f4', mode)[1],)))
        self.assertFalse(self.f.builds)

    def test_database_reuses_matching_layout_but_searches_different_layout(self):
        database = TuningDatabase(Path(self.f.temp.name) / 'tuning.sqlite')
        def search(mode):
            return tune_cached(self.f.kernel, {'x': self.f.x}, self.f.configs,
                database=database, rounds=2, warmups=0, repetitions=1,
                **self.options(outputs=(destination((8,), 'f4', mode)[1],)))
        first = search('padded')
        with patch('aks.tuning.time.perf_counter_ns', side_effect=AssertionError('no retiming')):
            second = search('padded')
        third = search('reverse')
        self.assertFalse(first.reused)
        self.assertTrue(second.reused)
        self.assertFalse(third.reused)
        self.assertNotEqual(first.report['context']['outputs'], third.report['context']['outputs'])

    def test_wrong_strided_candidate_still_aborts(self):
        self.f.wrong = True
        with self.assertRaises(AssertionError):
            self.f.run_tune(outputs=(destination((8,), 'f4', 'padded')[1],))
        self.assertEqual(len(self.f.builds), 1)

    def test_gemm_generators_expand_axes_without_changing_defaults(self):
        target = Target('aarch64-linux-gnu', features=('sme', 'sve', 'sve2', 'sme-f32f32', 'sme-i8i32'),
                        sve_bits=512, sme_bits=512)
        generators = (lambda **kw: fp32_gemm_candidates(target, **kw),
                      lambda **kw: packed_gemm_candidates(target, 'i8', **kw))
        for generate in generators:
            default = generate(threads=2)
            self.assertEqual(default, generate(threads=2, task_axes=(0,), output_layout='contiguous'))
            expanded = generate(threads=2, task_axes=(1, 0), output_layout='strided')
            self.assertEqual(len(expanded), len(default) // 4 * 7)
            self.assertEqual([c.schedule.task_axis for c in expanded[:7]], [0, 1, 1, 1, 0, 0, 0])
            self.assertTrue(all(c.schedule.output_layout == 'strided' for c in expanded))
            self.assertEqual(generate(threads=1, task_axes=(0, 1)), generate(threads=1))
            for axes in ((), (0, 0), (2,), (True,), '01'):
                with self.assertRaises(ValueError): generate(task_axes=axes)
            with self.assertRaises(ValueError): generate(output_layout='unknown')


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeLayoutTuningTests(unittest.TestCase):
    def test_search_restore_database_and_aot_both_axes_and_backends(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temp.name)) / 'layout-tuning'
        root.mkdir(parents=True)
        database = TuningDatabase(root / 'policies.sqlite')
        cpus = CpuTopology.host().select(2, policy='compact')
        rng = np.random.default_rng(3971)
        with NativePool(2, cpus=cpus, compiler=compiler) as pool:
            for dtype, shape in (('f32', (5, 41, 13)), ('i8', (17, 9, 23))):
                m, n, k = shape
                npdtype = 'f4' if dtype == 'f32' else 'i1'
                a = rng.integers(-3, 4, (m, k)).astype(npdtype)
                b = rng.integers(-3, 4, (k, n)).astype(npdtype)
                kernel = Kernel('layout_search_' + dtype,
                                input_tensor('a', a.shape, dtype) @ input_tensor('b', b.shape, dtype))
                for backend in ('c', 'llvm'):
                    base = Schedule(matrix_engine='sme', tile=(16, 32, 32))
                    configs = (TuningConfig(base, backend),
                               TuningConfig(replace(base, output_layout='strided'), backend),
                               *(TuningConfig(replace(base, output_layout='strided', threads=2,
                                     task_axis=axis, task_rows=4, task_policy='static'), backend)
                                 for axis in (0, 1)))
                    for mode in ('transpose', 'reverse', 'padded'):
                        for objective in ('checked', 'native'):
                            name = f'{dtype}-{backend}-{mode}-{objective}'
                            with self.subTest(name=name):
                                outdtype = 'f4' if dtype == 'f32' else 'i4'
                                storage, out, touched = destination((m, n), outdtype, mode)
                                reference = a.astype('f8' if dtype == 'f32' else 'i4') @ b.astype('f8' if dtype == 'f32' else 'i4')
                                options = dict(compiler=compiler, pool=pool, target=pool.target,
                                    rtol=0, atol=0, environment={'memory': 'caller-default-first-touch'},
                                    objective=objective)
                                search = dict(rounds=4, repetitions=2, warmups=1, max_seconds=240,
                                              preflight=PreflightPolicy(max_tasks=20))
                                result = tune_cached(kernel, {'a': a, 'b': b}, configs, database=database,
                                    outputs=(out,), reference=(reference,), **search, **options)
                                self.assertFalse(result.reused)
                                self.assertEqual([r['status'] for r in result.report['candidates']],
                                                 ['unsupported', 'measured', 'measured', 'measured'])
                                path = root / (name + '.json')
                                result.save(path)
                                self.assertEqual(load_tuning_report(path), result.report)
                                np.testing.assert_array_equal(out, reference)
                                np.testing.assert_array_equal(storage[~touched], 93)
                                # The same layout at a new address can reuse code and policy.
                                fresh_storage, fresh, fresh_touched = destination((m, n), outdtype, mode)
                                anew, bnew = a.copy() + np.array(1, dtype=npdtype), b.copy()
                                fresh_reference = anew.astype(reference.dtype) @ bnew.astype(reference.dtype)
                                with patch('subprocess.run', side_effect=AssertionError('unexpected rebuild')), \
                                     patch('aks.tuning.time.perf_counter_ns', side_effect=AssertionError('unexpected retiming')):
                                    restored = restore_tuning(path, kernel, {'a': anew, 'b': bnew}, configs,
                                        outputs=(fresh,), reference=(fresh_reference,), **options)
                                    cached = tune_cached(kernel, {'a': anew, 'b': bnew}, configs, database=database,
                                        outputs=(fresh,), reference=(fresh_reference,), **search, **options)
                                self.assertTrue(restored.reused and cached.reused)
                                np.testing.assert_array_equal(fresh, fresh_reference)
                                export_bundle(result.call.executable, root / (name + '-aot'))
                                with patch('subprocess.run', side_effect=AssertionError('AOT compiled')):
                                    loaded = OperatorBundle(root / (name + '-aot')).load(
                                        **({'pool': pool} if result.configuration.schedule.threads > 1 else {}))
                                    loaded.prepare(a=anew, b=bnew, outputs=(fresh,))()
                                np.testing.assert_array_equal(fresh, fresh_reference)
                                np.testing.assert_array_equal(fresh_storage[~fresh_touched], 93)


if __name__ == '__main__':
    unittest.main()
