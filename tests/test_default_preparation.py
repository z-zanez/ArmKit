"""Serial FP32 preparation policy keeps numerical and task-grid boundaries."""
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, jit, load_function
from aks.auto_schedule import _default_schedule, _default_serial_preparation, _iteration_seeds
from aks.jit import _plan_source
from test_auto_schedule import TARGET, offline_compiler


def product(a, b):
    return a @ b


def fused(a, b):
    return (a @ b).relu()


def graph(m=128, n=128, k=65, dtype='f32'):
    return Kernel('prepared_default', product(input_tensor('a', (m, k), dtype),
                                             input_tensor('b', (k, n), dtype)))


class DefaultPreparationTests(unittest.TestCase):
    def test_bfloat_rhs_layout_preserves_ordered_math_and_grid(self):
        compiler = offline_compiler()
        for bits in (128,256,512):
            target = replace(TARGET, sve_bits=bits, sme_bits=bits)
            lanes = bits//32
            for backend in ('llvm','c'):
                options = dict(compiler=compiler,target=target,backend=backend)
                for shape in ((4*lanes,8*lanes,2*lanes), (4*lanes+1,8*lanes+3,3*lanes)):
                    kernel = graph(*shape,dtype='bf16')
                    base = next(_iteration_seeds(kernel,target,backend,bf16_mode='strict')).schedule
                    selected = _default_serial_preparation(kernel,base,**options)
                    self.assertEqual(selected,replace(base,pack_rhs=True))
                    compiler._source(kernel,backend,selected,target)
                for shape in ((lanes,4*lanes,4*lanes),(4*lanes,4*lanes,2*lanes-1)):
                    kernel = graph(*shape,dtype='bf16')
                    base = next(_iteration_seeds(kernel,target,backend,bf16_mode='strict')).schedule
                    self.assertEqual(_default_serial_preparation(kernel,base,**options),base)

    def test_structural_geometry_across_vector_widths_and_backends(self):
        compiler = offline_compiler()
        for bits in (128, 256, 512):
            target = replace(TARGET, sve_bits=bits, sme_bits=bits)
            lanes = bits // 32
            for backend in ('llvm', 'c'):
                for m, n in ((4*lanes, 8*lanes), (16*lanes, 2*lanes)):
                    kernel = graph(m, n, 4*lanes+1)
                    base = _default_schedule(kernel, compiler=compiler, target=target, backend=backend)
                    selected = _default_serial_preparation(kernel, base, compiler=compiler,
                                                           target=target, backend=backend)
                    self.assertEqual(selected.tile[:2], (2*lanes, 2*lanes))
                    self.assertTrue(selected.za_pack and selected.pack_rhs and selected.streaming_packing)
                    self.assertEqual(selected.math_mode, 'strict')
                    self.assertEqual(selected.threads, 1)
                    compiler._source(kernel, backend, selected, target)

    def test_small_padded_other_precision_parallel_and_explicit_unchanged(self):
        compiler = offline_compiler()
        options = dict(compiler=compiler, target=TARGET, backend='llvm')
        for kernel in (graph(16,16,16), graph(63,65,31), graph(257,511,129),
                       graph(0,64,32), graph(64,64,0),
                       graph(dtype='i8')):
            base = _default_schedule(kernel, **options)
            self.assertEqual(_default_serial_preparation(kernel, base, **options), base)
        kernel = graph(512,512,512)
        base = _default_schedule(kernel, **options)
        parallel = replace(base, threads=4)
        self.assertEqual(_default_serial_preparation(kernel, parallel, **options), parallel)
        from aks.block_policy import DEFAULT_POLICY, apply
        with patch('aks.auto_schedule._default_serial_preparation', side_effect=AssertionError('unexpected preparation policy')):
            self.assertEqual(_plan_source(kernel, compiler, TARGET, 'llvm', base), (base, None))
            self.assertEqual(_plan_source(kernel, compiler, TARGET, 'llvm', None, task_grid=True),
                             (apply(base, DEFAULT_POLICY, automatic=True), None))

    def test_legality_workspace_and_unexpected_errors(self):
        compiler = offline_compiler()
        options = dict(compiler=compiler, target=TARGET, backend='llvm')
        kernel = graph()
        base = _default_schedule(kernel, **options)
        for error in (ValueError('unsupported'), NotImplementedError('unsupported')):
            with patch.object(compiler, 'inspect', side_effect=error):
                self.assertEqual(_default_serial_preparation(kernel, base, **options), base)
        with patch.object(compiler, 'inspect', return_value=SimpleNamespace(workspace_bytes=(1 << 30)+1)):
            self.assertEqual(_default_serial_preparation(kernel, base, **options), base)
        with patch.object(compiler, 'inspect', side_effect=RuntimeError('compiler defect')):
            with self.assertRaisesRegex(RuntimeError, 'compiler defect'):
                _default_serial_preparation(kernel, base, **options)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled LX2 validation')
class NativeDefaultPreparationTests(unittest.TestCase):
    def test_layouts_epilogue_guards_replay_and_export(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'default-preparation'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(143)
        for backend in ('llvm', 'c'):
            for layout in ('C', 'F', 'negative'):
                for operation in (product, fused):
                    a = rng.integers(-2,3,(96,65)).astype('f4')
                    b = np.array(rng.integers(-2,3,(65,128)), dtype='f4', order=layout if layout != 'negative' else 'C')
                    if layout == 'negative': a, b = a[:, ::-1], b[::-1, ::-1]
                    with jit(operation, compiler=compiler, backend=backend) as function:
                        compiled = function.compile(a,b)
                        self.assertTrue(compiled.schedule.streaming_packing)
                        self.assertEqual(compiled.schedule.tile[:2], (32,32))
                        output = guarded_empty((96,128), 'f4')
                        workspace = guarded_empty((compiled.workspace_bytes,), 'u1')
                        with compiled.prepare(a,b,outputs=output.array,workspace=workspace.array) as prepared:
                            for value in (1,2):
                                a[...] = value
                                expected = a.astype('f8') @ b.astype('f8')
                                if operation is fused: expected = np.maximum(expected,0)
                                prepared()
                                np.testing.assert_array_equal(output.array,expected)
                                output.check(); workspace.check()
                        bundle = compiled.export(root / f'{backend}-{layout}-{operation.__name__}')
                        with patch.object(Compiler,'build',side_effect=AssertionError('compiled on reload')):
                            with load_function(bundle) as loaded:
                                np.testing.assert_array_equal(loaded(a,b),expected)


if __name__ == '__main__': unittest.main()
