"""Default exp grouping, without named shapes or a public selection switch."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, jit, load_function
from aks.auto_schedule import _default_seeds, _seeds, _default_schedule
from test_auto_schedule import TARGET, offline_compiler
from test_sve_exp import check_exp


def pure(x): return x.exp()
def fused(x, bias): return (x * .5 + bias).exp() * .25 + x


class DefaultMathGroupTests(unittest.TestCase):
    def test_width_scaled_boundary_and_fallback_set(self):
        for bits in (128, 256, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            threshold = 4 * (bits // 32)
            for n in (0, 1, threshold-1, threshold, threshold+1, 4097):
                for shape in ((n,), (3, n)):
                    x = input_tensor('x', shape)
                    for expr in (x.exp(), fused(x, input_tensor('bias', ()))):
                        graph = Kernel('group_default', expr)
                        old = tuple(_seeds(graph, target, 'llvm', 'strict', 'contiguous'))
                        new = tuple(_default_seeds(graph, target, 'llvm'))
                        self.assertCountEqual(new, old)
                        extent = 3 * n if len(shape) == 2 and n > 1 else n
                        self.assertEqual(new[0].schedule.tile[1], (4 if extent >= threshold else 1)*bits//32)
                        self.assertEqual(new[0].schedule.math_mode, 'strict')
                        self.assertEqual(new[0].schedule.threads, 1)

    def test_complex_and_unrelated_paths_unchanged(self):
        x = input_tensor('x', (1024,))
        for expr in (x + 1, x.log(), x.sin()+x.cos(), x.exp().sum(), x.exp() + (-x).exp(),
                     (x.exp()*.01).exp(), (x, x.exp()), x.exp().reshape(4, 256),
                     input_tensor('h', (1024,), 'f16').exp()):
            graph = Kernel('unchanged', expr)
            self.assertEqual(tuple(_default_seeds(graph, TARGET, 'llvm')),
                             tuple(_seeds(graph, TARGET, 'llvm', 'strict', 'contiguous')))

    def test_lazy_legal_fallback_and_group_emission(self):
        compiler = offline_compiler()
        graph = Kernel('exp', input_tensor('x', (257,)).exp())
        for backend in ('llvm', 'c'):
            with patch.object(compiler, 'inspect', wraps=compiler.inspect) as inspect:
                selected = _default_schedule(graph, compiler=compiler, target=TARGET, backend=backend)
            self.assertEqual(inspect.call_count, 1)
            self.assertEqual(selected.tile, (1, 64, 1))
            compiler._source(graph, backend, selected, TARGET)
            original = compiler.inspect
            def reject(kernel, *, schedule, **kwargs):
                if schedule.tile[1] == 64: raise NotImplementedError('group rejected')
                return original(kernel, schedule=schedule, **kwargs)
            with patch.object(compiler, 'inspect', side_effect=reject):
                self.assertEqual(_default_schedule(graph, compiler=compiler, target=TARGET,
                                                   backend=backend).tile, (1, 16, 1))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled LX2')
class NativeDefaultMathGroupTests(unittest.TestCase):
    def test_default_layout_tail_guards_replay_and_export(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'default-math-group'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'cache')
        lanes = Target.host().sve_bits // 32
        for backend in ('llvm', 'c'):
            for shape in ((4*lanes,), (4*lanes+3,), (3, 4*lanes+3)):
                for layout in ('C', 'strided', 'negative'):
                    data = np.linspace(-10, 10, 2*np.prod(shape), dtype='f4')
                    x = (data[:np.prod(shape)] if layout == 'C' else data[::2]).reshape(shape)
                    if layout == 'negative': x = x[..., ::-1]
                    with jit(pure, compiler=compiler, backend=backend) as function:
                        compiled = function.compile(x)
                        self.assertEqual(compiled.schedule.tile[1], 4*lanes)
                        out, work = guarded_empty(shape, 'f4'), guarded_empty((compiled.workspace_bytes,), 'u1')
                        with compiled.prepare(x, outputs=out.array, workspace=work.array) as call:
                            for edge in (-90, 88.5, np.inf, np.nan):
                                x.flat[-1] = edge
                                check_exp(call(), x)
                                out.check()
                                work.check()
                        name = backend + '-' + 'x'.join(map(str, shape)) + '-' + layout
                        bundle = compiled.export(root / name)
                        with patch.object(Compiler, 'build', side_effect=AssertionError('recompiled')):
                            with load_function(bundle) as loaded: check_exp(loaded(x), x)

    def test_fused_parallel_and_explicit_schedule(self):
        from aks.runtime import Compiler
        from aks.pool import NativePool
        compiler = Compiler()
        x = np.linspace(-10, 10, 131089, dtype='f4')
        bias = np.array(.25, dtype='f4')
        expected = np.exp((x*.5 + bias).astype('f8')).astype('f4')*.25 + x
        for backend in ('llvm', 'c'):
            with NativePool(4, compiler=compiler) as pool:
                with jit(fused, compiler=compiler, backend=backend, pool=pool) as function:
                    compiled = function.compile(x, bias)
                    self.assertEqual(compiled.schedule.threads, 4)
                    np.testing.assert_allclose(compiled(x, bias), expected, rtol=2e-6, atol=2e-6)
            schedule = Schedule(matrix_engine='sve', tile=(1, Target.host().sve_bits//32, 1))
            with jit(pure, compiler=compiler, backend=backend, schedule=schedule) as function:
                with patch('aks.auto_schedule._default_seeds', side_effect=AssertionError('ranked')):
                    compiled = function.compile(x)
                self.assertEqual(compiled.schedule, schedule)
                check_exp(compiled(x), x)


if __name__ == '__main__': unittest.main()
