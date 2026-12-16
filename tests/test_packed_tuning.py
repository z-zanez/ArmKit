from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (CpuTopology, DType, Kernel, Schedule, Target, TuningConfig, TuningDatabase,
                 bfloat16_dtype, block_scaled_matmul, input_tensor,
                 load_tuning_report, packed_gemm_candidates, restore_tuning, tune, tune_cached)
from aks.arm import lower_sme, lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter, VectorCEmitter, VectorLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from aks.partition import partition


FEATURES = ('sve', 'sve2', 'sme', 'sme-i8i32', 'sme-f16f32', 'sme-b16f32')


def target(bits=512, features=FEATURES):
    return Target('aarch64-linux-gnu', features=features, sme_bits=bits)


def candidates(dtype, **kwargs):
    return packed_gemm_candidates(kwargs.pop('target', target()), dtype,
        **({'bf16_mode': 'sme-standard'} if dtype == 'bf16' else {}), **kwargs)


def kernel_for(dtype, grouped=False):
    a, b = input_tensor('a', (29, 19), dtype), input_tensor('b', (19, 35), dtype)
    if grouped:
        sa, sb = input_tensor('sa', (5, 3)), input_tensor('sb', (3, 4))
        value = block_scaled_matmul(a, b, sa, sb, block=(7, 11, 7))
    else:
        value = a @ b
    return Kernel('packed_tuning_' + dtype + ('_grouped' if grouped else ''), value)


def bfloat_output_configs(observed, backend):
    return (TuningConfig(Schedule(), backend),
            TuningConfig(Schedule(matrix_engine='sve', tile=(1, observed.sve_bits // 32, 1)), backend))


class PackedCandidateTests(unittest.TestCase):
    def test_bfloat_output_configs_lower_before_native_search(self):
        x = input_tensor('x', (67,), 'bf16')
        kernel = Kernel('bfloat_output_tuning', x * 2)
        for bits in (128, 512, 2048):
            observed = Target('aarch64-linux-gnu', features=FEATURES, sme_bits=bits, sve_bits=bits)
            for backend in ('c', 'llvm'):
                scalar, vector = bfloat_output_configs(observed, backend)
                program = lower(kernel, scalar.schedule)
                (CEmitter if backend == 'c' else LLVMEmitter)().emit(program)
                program = lower_sve(kernel, vector.schedule, observed)
                source = (VectorCEmitter if backend == 'c' else VectorLLVMEmitter)().emit(program)
                self.assertNotIn('aks_sme_body', source)
                if backend == 'llvm':
                    from llvmlite import binding
                    binding.parse_assembly(source).verify()

    def test_capabilities_are_per_dtype_and_require_streaming_width(self):
        required = {'i8': 'sme-i8i32', 'f16': 'sme-f16f32', 'bf16': 'sme-b16f32'}
        for dtype, feature in required.items():
            self.assertEqual(candidates(dtype, target=Target('other')), ())
            self.assertEqual(candidates(dtype, target=target(None)), ())
            for missing in ('sme', 'sve', 'sve2', feature):
                features = tuple(f for f in FEATURES if f != missing)
                if missing == 'sme': features = tuple(f for f in features if not f.startswith('sme-'))
                observed = target(None if missing == 'sme' else 512, features)
                self.assertEqual(candidates(dtype, target=observed), ())
            minimal = target(512, ('sme', 'sve', 'sve2', feature))
            self.assertEqual(len(candidates(dtype, target=minimal)), 3)

    def test_streaming_lengths_tiles_and_serialization(self):
        for bits in range(128, 2049, 128):
            for dtype in ('i8', 'f16', 'bf16'):
                configs = candidates(dtype, target=target(bits), za_tiles=(1, 2, 3, 4),
                                     k_blocks=(4, 32), tile_orders=('column-major', 'row-major'))
                self.assertEqual(len(configs), 16)
                self.assertEqual([c.schedule.tile for c in configs[:8]],
                    [(bits // 32, bits // 32 * n, k) for n in (1, 2, 3, 4) for k in (4, 32)])
                for config in configs:
                    self.assertEqual(Schedule(**config.schedule.to_dict()), config.schedule)
                    self.assertEqual(config.schedule.bf16_mode,
                                     'sme-standard' if dtype == 'bf16' else 'strict')
        self.assertEqual(candidates(DType.I8), candidates('i8'))

    def test_cross_product_order_parallel_policies_and_pairing_limits(self):
        configs = candidates('i8', block_scaled=True, scale_pairings=(False, True),
            za_tiles=(1, 2, 3, 4), k_blocks=(4, 32), threads=3,
            tile_orders=('row-major', 'column-major'), backend='c')
        self.assertEqual(len(configs), (4 + 2) * 2 * 2 * 4)
        self.assertEqual(len(set(configs)), len(configs))
        for start in range(0, len(configs), 4):
            group = configs[start:start + 4]
            self.assertEqual([c.schedule.threads for c in group], [1, 3, 3, 3])
            self.assertEqual([c.schedule.task_policy for c in group], ['dynamic', 'caller', 'static', 'dynamic'])
            self.assertTrue(all(c.backend == 'c' for c in group))
            if group[0].schedule.pair_scale_groups:
                self.assertLessEqual(group[0].schedule.tile[1], 32)
        self.assertEqual(candidates('i8', block_scaled=True, scale_pairings=[True], za_tiles=[2])[0].schedule.tile,
                         (16, 32, 32))

    def test_invalid_options_fail_even_without_hardware(self):
        invalid = ({'threads': 0}, {'threads': True}, {'backend': 'cuda'}, {'block_scaled': 1},
            {'za_tiles': ()}, {'za_tiles': (0,)}, {'za_tiles': (5,)}, {'za_tiles': (True,)},
            {'za_tiles': (1, 1)}, {'k_blocks': (2,)}, {'k_blocks': (0,)}, {'k_blocks': (4, 4)},
            {'k_blocks': (True,)}, {'tile_orders': 'row-major'}, {'tile_orders': ('other',)},
            {'tile_orders': ('row-major', 'row-major')}, {'scale_pairings': (1,)},
            {'scale_pairings': (True,)}, {'bf16_mode': 'sme-standard'},
            {'block_scaled': True, 'scale_pairings': (True,), 'za_tiles': (3, 4)})
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                packed_gemm_candidates(Target('other'), 'i8', **kwargs)
        for dtype in ('f32', 'u8', None, [], 'FP16'):
            with self.subTest(dtype=dtype), self.assertRaises(ValueError):
                packed_gemm_candidates(Target('other'), dtype)
        with self.assertRaises(TypeError): packed_gemm_candidates(None, 'i8')
        for dtype in ('f16', 'bf16'):
            with self.assertRaises(ValueError): candidates(dtype, block_scaled=True)
            self.assertEqual(candidates(dtype, k_blocks=(2,))[0].schedule.tile[2], 2)
        with self.assertRaisesRegex(ValueError, 'explicit sme-standard'):
            packed_gemm_candidates(Target('other'), 'bf16')

    def test_generated_candidates_lower_in_both_emitters_and_partitioned_tasks(self):
        for dtype, grouped in (('i8', False), ('f16', False), ('bf16', False), ('i8', True)):
            kernel = kernel_for(dtype, grouped)
            for bits in (128, 512, 2048):
                configs = candidates(dtype, target=target(bits), za_tiles=(1, 3), k_blocks=(4, 32),
                    threads=2, tile_orders=('row-major', 'column-major'), block_scaled=grouped,
                    scale_pairings=(False, True) if grouped else (False,))
                for config in configs:
                    serial = replace(config.schedule, threads=1, task_rows=0, task_policy='dynamic')
                    kernels = [t.kernel for t in partition(kernel, config.schedule).tasks] if config.schedule.threads > 1 else [kernel]
                    for part in kernels:
                        lowered = lower_sme(part, serial, target(bits))
                        for emitter in (ArmCEmitter, ArmLLVMEmitter):
                            source = emitter().emit(lowered)
                            self.assertNotIn('cblas', source)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'scheduled SME job and BF16 dtype provider required')
class NativePackedTuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'packed-tuning'
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.compiler = Compiler(cache_dir=cls.root / 'cache')
        cls.pool = NativePool(2, cpus=CpuTopology.host().select(2, policy='compact'), compiler=cls.compiler)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.temp.cleanup()

    def exercise(self, dtype, grouped, backend):
        kernel = kernel_for(dtype, grouped)
        storage = {'i8': np.int8, 'f16': np.float16, 'bf16': bfloat16_dtype()}[dtype]
        rng = np.random.default_rng(92741)
        values = {'a': rng.integers(-4, 5, (29, 19)).astype(storage),
                  'b': rng.integers(-4, 5, (19, 35)).astype(storage)}
        if grouped:
            values.update(sa=(rng.integers(-4, 5, (5, 3)) / 16).astype('f4'),
                          sb=(rng.integers(-4, 5, (3, 4)) / 32).astype('f4'))

        # Binary-rational inputs keep every partial sum exactly representable,
        # including SME's explicitly selected BF16 standard arithmetic.
        def expected():
            a, b = values['a'].astype('f8'), values['b'].astype('f8')
            if not grouped: return a @ b
            out = np.zeros((29, 35), 'f8')
            for g in range(3):
                start, stop = g * 7, min((g + 1) * 7, 19)
                out += (a[:, start:stop] @ b[start:stop]) * values['sa'][np.arange(29) // 7, g, None] * values['sb'][g, np.arange(35) // 11]
            return out

        choices = candidates(dtype, target=self.pool.target, backend=backend, threads=2,
            za_tiles=(1, 2), k_blocks=(4, 32), tile_orders=('row-major', 'column-major'),
            block_scaled=grouped, scale_pairings=(False, True) if grouped else (False,))
        configs = (choices[0], choices[5], choices[-2], choices[-1])
        capacity = max(self.compiler.inspect(kernel, backend=backend, schedule=c.schedule,
                                             target=self.pool.target).workspace_bytes for c in configs)
        db = TuningDatabase(self.root / (dtype + str(grouped) + backend + '.sqlite3'))
        output = np.empty((29, 35), 'i4' if dtype == 'i8' and not grouped else 'f4')
        for objective in ('checked', 'native'):
            scratch = np.empty(capacity, 'u1')
            options = dict(compiler=self.compiler, pool=self.pool, target=self.pool.target,
                outputs=(output,), rtol=0, atol=0, environment={'memory': 'caller-shared-default-first-touch'},
                workspace_limit=capacity, objective=objective)
            result = tune_cached(kernel, values, configs, database=db, reference=(expected(),),
                workspace=scratch, rounds=4, repetitions=2, warmups=1, **options)
            self.assertFalse(result.reused)
            self.assertTrue(all(r['status'] == 'measured' for r in result.report['candidates']))
            self.assertEqual(result.report['retained_workspace_bytes'], capacity)
            self.assertIs(result.call.workspace, scratch)
            path = self.root / (dtype + str(grouped) + backend + objective + '.json')
            result.save(path)
            self.assertEqual(load_tuning_report(path), result.report)
            values['a'][:] = rng.integers(-4, 5, values['a'].shape).astype(storage)
            reference = expected()
            fresh = np.empty_like(scratch)
            with patch('aks.tuning_database.tune', side_effect=AssertionError('unexpected search')), \
                 patch('subprocess.run', side_effect=AssertionError('unexpected compilation')):
                restored = tune_cached(kernel, values, configs, database=db, reference=(reference,),
                    workspace=fresh, rounds=4, repetitions=2, warmups=1, **options)
                saved = restore_tuning(path, kernel, values, configs, reference=(reference,), workspace=fresh, **options)
            for call in (restored, saved):
                self.assertTrue(call.reused)
                self.assertIs(call.call.workspace, fresh)
                np.testing.assert_array_equal(call.call()[0], reference)
            self.assertEqual(restored.cache_key, result.cache_key)

    def test_int8_llvm(self): self.exercise('i8', False, 'llvm')
    def test_int8_c(self): self.exercise('i8', False, 'c')
    def test_fp16_llvm(self): self.exercise('f16', False, 'llvm')
    def test_fp16_c(self): self.exercise('f16', False, 'c')
    def test_bf16_llvm(self): self.exercise('bf16', False, 'llvm')
    def test_bf16_c(self): self.exercise('bf16', False, 'c')
    def test_grouped_int8_llvm(self): self.exercise('i8', True, 'llvm')
    def test_grouped_int8_c(self): self.exercise('i8', True, 'c')

    def test_bfloat_output_dual_backend_search_and_replay(self):
        x = input_tensor('x', (67,), 'bf16')
        kernel = Kernel('bfloat_output_tuning', x * 2)
        values = (np.arange(67, dtype='f4') / 8).astype(bfloat16_dtype())
        for backend in ('llvm', 'c'):
            configs = bfloat_output_configs(self.pool.target, backend)
            for objective in ('checked', 'native'):
                result = tune(kernel, {'x': values}, configs, compiler=self.compiler,
                    target=self.pool.target, reference=(values.astype('f4') * 2,), rtol=0, atol=0,
                    environment={'memory': 'caller-default-first-touch'}, objective=objective,
                    rounds=4, repetitions=2, warmups=1)
                self.assertTrue(all(r['status'] == 'measured' for r in result.report['candidates']))
                for multiplier in (1, -1):
                    values *= multiplier
                    np.testing.assert_array_equal(result.call()[0].astype('f4'), values.astype('f4') * 2)


if __name__ == '__main__':
    unittest.main()
