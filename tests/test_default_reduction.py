"""Default accumulator selection is structural and preserves ordered sums."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, jit, load_function
from aks.auto_schedule import _default_schedule, _default_seeds, _seeds
from test_auto_schedule import TARGET, offline_compiler


def expression(x):
    return (x * x).sum(order='reassociated').sqrt()


class DefaultReductionTests(unittest.TestCase):
    def test_width_threshold_and_complete_fallback_set(self):
        for bits in (128, 256, 512):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            threshold = 16 * (bits // 32)
            for n in (0, 1, threshold-1, threshold, threshold+1, 1024):
                x = input_tensor('x', (n,))
                for output in (x.sum(order='reassociated'), expression(x),
                               (x * .25 + x.abs()).sum(order='reassociated')):
                    kernel = Kernel('sum_default', output)
                    old = tuple(_seeds(kernel, target, 'llvm', 'strict', 'contiguous'))
                    new = tuple(_default_seeds(kernel, target, 'llvm'))
                    if output.op == 'sqrt':
                        self.assertEqual(new[0].schedule, Schedule(matrix_engine='sve',
                            tile=(1, 4*(bits//32), 1), math_mode='fast'))
                        new = new[1:]
                    self.assertCountEqual(new, old)
                    self.assertEqual(new[0].schedule.tile[1], bits // 32 * (4 if n >= threshold else 1))
                    self.assertEqual(new[0].schedule.math_mode, 'strict')
                    self.assertEqual(new[0].schedule.vector_loop, 'masked')

    def test_unsupported_expressions_remain_unchanged(self):
        x = input_tensor('x', (1024,))
        outputs = (x.sum(order='ordered'), x.exp().sum(order='reassociated'),
                   x.sqrt().sum(order='reassociated'), x + 1,
                   (x, x.sum(order='reassociated')),
                   x.reshape(4, 256).sum(order='reassociated'),
                   input_tensor('half', (1024,), 'f16').sum(order='reassociated'))
        for output in outputs:
            graph = Kernel('unchanged', output)
            self.assertEqual(tuple(_default_seeds(graph, TARGET, 'llvm')),
                             tuple(_seeds(graph, TARGET, 'llvm', 'strict', 'contiguous')))
        target = Target('aarch64-linux-gnu')
        graph = Kernel('portable', expression(x))
        self.assertEqual(tuple(_default_seeds(graph, target, 'c')),
                         tuple(_seeds(graph, target, 'c', 'strict', 'contiguous')))

    def test_lazy_inspection_and_rejected_wide_fallback(self):
        compiler = offline_compiler()
        graph = Kernel('reduction', expression(input_tensor('x', (1025,))))
        for backend in ('llvm', 'c'):
            options = dict(compiler=compiler, target=TARGET, backend=backend)
            with patch.object(compiler, 'inspect', wraps=compiler.inspect) as inspect:
                selected = _default_schedule(graph, **options)
            self.assertEqual(inspect.call_count, 1)
            self.assertEqual(selected.tile, (1, 64, 1))
            compiler._source(graph, backend, selected, TARGET)
            original = compiler.inspect
            def reject(kernel, *, schedule, **kwargs):
                if schedule.tile[1] == 64:
                    raise NotImplementedError('wide lowering unavailable')
                return original(kernel, schedule=schedule, **kwargs)
            with patch.object(compiler, 'inspect', side_effect=reject):
                self.assertEqual(_default_schedule(graph, **options).tile, (1, 16, 1))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm validation')
class NativeDefaultReductionTests(unittest.TestCase):
    def test_tail_layout_replay_and_compiler_disabled_export(self):
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'default-reduction'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'cache')
        for backend in ('llvm', 'c'):
            for layout in ('contiguous', 'strided', 'negative'):
                data = (np.arange(514, dtype='f4') % 7 - 3) / 8
                x = data[:257] if layout == 'contiguous' else data[::2]
                if layout == 'negative': x = x[::-1]
                with jit(expression, compiler=compiler, backend=backend) as function:
                    compiled = function.compile(x)
                    self.assertEqual(compiled.schedule.tile[1], Target.host().sve_bits // 8)
                    for scale in (1, 2):
                        x *= scale
                        expected = np.sqrt(np.sum(x.astype('f8') ** 2))
                        np.testing.assert_allclose(compiled(x), expected, rtol=3e-6)
                    bundle = compiled.export(root / (backend + '-' + layout))
                    with patch.object(Compiler, 'build', side_effect=AssertionError('compiled on reload')):
                        with load_function(bundle) as loaded:
                            np.testing.assert_allclose(loaded(x), expected, rtol=3e-6)
                explicit = Schedule(matrix_engine='sve', tile=(1, 16, 1))
                with jit(expression, compiler=compiler, backend=backend, schedule=explicit) as function:
                    with patch('aks.auto_schedule._default_seeds', side_effect=AssertionError('explicit schedule ranked')):
                        compiled = function.compile(x)
                    self.assertEqual(compiled.schedule, explicit)
                    np.testing.assert_allclose(compiled(x), expected, rtol=3e-6)


if __name__ == '__main__': unittest.main()
