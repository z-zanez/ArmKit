"""Default source products honor a pool without changing explicit policies."""
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, jit, load_function
from aks.auto_schedule import _default_parallel_schedule, _default_schedule
from aks.jit import _plan_source
from test_auto_schedule import TARGET, offline_compiler


def product(a, b):
    return (a @ b).relu()


def graph(m=512, n=512, k=512, dtype='f32'):
    return Kernel('default_pool', product(input_tensor('a', (m, k), dtype),
                                          input_tensor('b', (k, n), dtype)))


class DefaultParallelTests(unittest.TestCase):
    def test_real_lowering_pool_budget_and_semantics(self):
        compiler = offline_compiler()
        for backend in ('c', 'llvm'):
            for dtype in ('f32', 'f16', 'i8', 'bf16'):
                kernel = graph(257, 511, 129, dtype)
                original = kernel.to_json()
                serial, _ = _plan_source(kernel, compiler, TARGET, backend, None)
                selected, composition = _plan_source(kernel, compiler, TARGET, backend, None, workers=4)
                self.assertIsNone(composition)
                self.assertEqual(selected.threads, 4)
                self.assertTrue(selected.task_shape)
                # Parallel shared preparation keeps its policy; the serial
                # paths independently enable strict BF16 panels or FP16 ZA packing.
                expected = replace(serial, pack_rhs=False) if dtype == 'bf16' else serial
                if dtype == 'f16':
                    base = _default_schedule(kernel, compiler=compiler, target=TARGET, backend=backend)
                    expected = replace(serial, za_pack=False, tile=base.tile)
                self.assertEqual(replace(selected, threads=1, task_shape=(),
                    task_policy=serial.task_policy, shared_packing=False), expected)
                self.assertEqual(selected.bf16_mode, 'sme-standard' if dtype == 'bf16' else 'strict')
                self.assertEqual(selected.math_mode, 'strict')
                self.assertEqual(kernel.to_json(), original)
                compiler.inspect(kernel, target=TARGET, backend=backend, schedule=selected)

    def test_explicit_grid_small_empty_and_scalar_remain_unchanged(self):
        compiler = offline_compiler()
        for kernel in (graph(16, 16, 16), graph(128, 128, 128), graph(0, 64, 32),
                       graph(64, 64, 0), Kernel('vec', input_tensor('x', (64,)) + 1)):
            serial, _ = _plan_source(kernel, compiler, TARGET, 'llvm', None)
            selected, _ = _plan_source(kernel, compiler, TARGET, 'llvm', None, workers=32)
            self.assertEqual(selected, serial)
        kernel = graph()
        explicit = Schedule(matrix_engine='sme', tile=(16, 32, 32))
        with patch('aks.auto_schedule._default_parallel_schedule', side_effect=AssertionError('unexpected planning')):
            self.assertEqual(_plan_source(kernel, compiler, TARGET, 'llvm', explicit, workers=4),
                             (explicit, None))
            grid, _ = _plan_source(kernel, compiler, TARGET, 'llvm', None, workers=4, task_grid=True)
            self.assertEqual(grid.threads, 1)

    def test_known_failures_workspace_and_unexpected_error(self):
        compiler = offline_compiler()
        kernel = graph()
        base = _default_schedule(kernel, compiler=compiler, target=TARGET, backend='llvm')
        options = dict(compiler=compiler, target=TARGET, backend='llvm', workers=4)
        original = compiler.inspect
        def reject_shared(kernel, *, schedule, **kwargs):
            if schedule.shared_packing:
                raise NotImplementedError('unsupported shared packing')
            return original(kernel, schedule=schedule, **kwargs)
        with patch.object(compiler, 'inspect', side_effect=reject_shared):
            private = _default_parallel_schedule(kernel, base, **options)
        self.assertEqual(private.threads, 4)
        self.assertFalse(private.shared_packing)
        for error in (ValueError('unsupported'), NotImplementedError('unsupported')):
            with patch.object(compiler, 'inspect', side_effect=error) as inspect:
                self.assertEqual(_default_parallel_schedule(kernel, base, **options), base)
                self.assertLessEqual(inspect.call_count, 6)
        with patch.object(compiler, 'inspect', return_value=SimpleNamespace(workspace_bytes=(1 << 30) + 1)):
            self.assertEqual(_default_parallel_schedule(kernel, base, **options), base)
        with patch.object(compiler, 'inspect', side_effect=RuntimeError('compiler defect')):
            with self.assertRaisesRegex(RuntimeError, 'compiler defect'):
                _default_parallel_schedule(kernel, base, **options)

    def test_batched_product(self):
        compiler = offline_compiler()
        kernel = Kernel('batched', input_tensor('a', (4, 128, 129)) @ input_tensor('b', (129, 256)))
        selected, composition = _plan_source(kernel, compiler, TARGET, 'llvm', None, workers=4)
        self.assertIsNone(composition)
        self.assertEqual(selected.threads, 4)
        self.assertEqual(len(selected.task_shape), 3)

    def test_sve_dispatch_requires_vector_work_per_worker(self):
        compiler = offline_compiler()
        for bits in (128,256,512):
            target = replace(TARGET,sve_bits=bits)
            schedule = Schedule(matrix_engine='sve',tile=(1,bits//32,1))
            for workers in (4,32):
                threshold = 4*workers*256*(bits//32)
                options = dict(compiler=compiler,target=target,backend='llvm',workers=workers)
                for work in (1,threshold-1):
                    kernel=graph(1,1,work,'bf16')
                    with patch.object(compiler,'inspect',side_effect=AssertionError('tiny work inspected')):
                        self.assertEqual(_default_parallel_schedule(kernel,schedule,**options),schedule)
                kernel=graph(1,1,threshold,'bf16')
                with patch('aks.auto_schedule.gemm_task_shapes',return_value=((1,1),)):
                    with patch.object(compiler,'inspect',return_value=SimpleNamespace(workspace_bytes=0)):
                        self.assertEqual(_default_parallel_schedule(kernel,schedule,**options).threads,workers)

    def test_bfloat_small_defaults_serial_and_larger_policy_retained(self):
        compiler=offline_compiler()
        for backend in ('llvm','c'):
            for shape in ((16,16,16),(63,65,31)):
                kernel=graph(*shape,dtype='bf16')
                serial,_=_plan_source(kernel,compiler,TARGET,backend,None)
                selected,composition=_plan_source(kernel,compiler,TARGET,backend,None,workers=32)
                self.assertIsNone(composition)
                self.assertEqual(selected,serial)
            kernel=graph(256,256,256,'bf16')
            selected,_=_plan_source(kernel,compiler,TARGET,backend,None,workers=32)
            self.assertEqual(selected.threads,32)

    def test_matrix_vector_dispatch_boundary(self):
        compiler=offline_compiler()
        for backend in ('llvm','c'):
            for rows,workers in ((257,1),(513,4)):
                kernel=graph(rows,1,129)
                selected,_=_plan_source(kernel,compiler,TARGET,backend,None,workers=4)
                self.assertEqual(selected.threads,workers)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires LX2 allocation')
class NativeDefaultParallelTests(unittest.TestCase):
    def test_native_layouts_replay_guards_and_export(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler()
        rng = np.random.default_rng(517)
        for backend in ('llvm', 'c'):
            directory = Path(os.environ['AKS_TEST_ARTIFACTS']) / ('default-parallel-' + backend)
            directory.mkdir(parents=True, exist_ok=False)
            with NativePool(4, compiler=compiler) as pool:
                for layout in ('C', 'F', 'negative'):
                    a = rng.integers(-2, 3, (257, 129)).astype('f4')
                    b = np.array(rng.integers(-2, 3, (129, 511)), dtype='f4', order='F' if layout == 'F' else 'C')
                    if layout == 'negative':
                        a, b = a[:, ::-1], b[::-1, ::-1]
                    with jit(product, compiler=compiler, backend=backend, pool=pool) as function:
                        compiled = function.compile(a, b)
                        self.assertEqual(compiled.schedule.threads, 4)
                        output = guarded_empty((257, 511), 'f4')
                        workspace = guarded_empty((compiled.workspace_bytes,), 'u1')
                        with compiled.prepare(a, b, outputs=output.array, workspace=workspace.array) as call:
                            for value in (1, 2):
                                a[...] = value
                                expected = np.maximum(a.astype('f8') @ b.astype('f8'), 0)
                                np.testing.assert_array_equal(call(), expected)
                                output.check()
                                workspace.check()
                        bundle = compiled.export(Path(directory) / layout)
                        with patch.object(Compiler, '__init__', side_effect=AssertionError('compiler on load')):
                            with load_function(bundle, pool=pool) as loaded:
                                np.testing.assert_array_equal(loaded(a, b), expected)
                    print('NATIVE_DEFAULT_PARALLEL_PASS', backend, layout, flush=True)


if __name__ == '__main__':
    unittest.main()
