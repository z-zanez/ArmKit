"""Last-use proofs for coordinate-local matrix epilogue destinations."""
from types import SimpleNamespace
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from aks import Buffer, Kernel, input_tensor, load_block, store_block
from aks.ir import as_tensor
from aks.region_epilogue import terminal_state_destinations
from aks.source_memory import buffer_input, memory_operation


class TerminalStateEpilogueTests(unittest.TestCase):
    def test_fused_export_owns_the_product_placeholder_lifetime(self):
        from aks.lowering import Instruction
        from aks.region_sme import RegionSMELowerer
        a, b = input_tensor('a', (17, 16)), input_tensor('b', (16, 33))
        product = a @ b
        marker = Instruction('workspace_begin', attrs={'buffer': 64})
        driver = SimpleNamespace(row_epilogue=SimpleNamespace(product=product),
                                 workspace_begin=lambda node: marker)
        self.assertEqual(RegionSMELowerer.begin_matrix_output(driver, product), [])
        self.assertEqual(RegionSMELowerer.begin_matrix_output(driver, a), [marker])
        driver.row_epilogue = None
        self.assertEqual(RegionSMELowerer.begin_matrix_output(driver, product), [marker])

    def test_last_use_and_other_export(self):
        old = input_tensor('old', (17, 33))
        a, b = input_tensor('a', (17, 16)), input_tensor('b', (16, 33))
        scaled, product = old * .5, a @ b
        output = scaled + product
        groups = tuple((n,) for n in Kernel('proof', output).nodes)
        start = next(i for i, group in enumerate(groups) if group[0] is product)
        driver = SimpleNamespace(materialized={old: (0, 'f32')})
        plan = SimpleNamespace(selected={product, output}, exports=(output,))
        self.assertEqual(terminal_state_destinations(driver, plan, groups, start,
            (output,), {output: old}), {output: old})
        self.assertEqual(terminal_state_destinations(driver, plan, groups, start,
            (output, old), {output: old}), {})

    def test_later_effect_alias_and_multiple_exports(self):
        old, alias = input_tensor('old', (17, 33)), input_tensor('alias', (17, 33))
        a, b = input_tensor('a', (17, 16)), input_tensor('b', (16, 33))
        output = old * .5 + a @ b
        product = next(n for n in Kernel('proof', output).nodes if n.op == 'matmul')
        driver = SimpleNamespace(materialized={old: (0, 'f32'), alias: (0, 'f32')})
        plan = SimpleNamespace(selected={product, output}, exports=(output,))
        sink = buffer_input('sink', (1,))
        write = memory_operation(as_tensor(0, 'i32'), sink, 0, alias.sum().sum(), operation='write')
        groups = tuple((n,) for n in Kernel('proof', (output, write)).nodes)
        start = next(i for i, group in enumerate(groups) if group[0] is product)
        self.assertEqual(terminal_state_destinations(driver, plan, groups, start,
            (output,), {output: old}), {})
        plan.exports = (output, alias)
        self.assertEqual(terminal_state_destinations(driver, plan, groups[:start+2], start,
            (output, alias), {output: old}), {})


def residual_matrix(a: Buffer, b: Buffer, c: Buffer, out: Buffer, count, dtype='f32'):
    state = load_block(a, (0, 0), a.shape)
    for i in range(count):
        left = load_block(b, (0, 0), b.shape) * (1.0 + i * .125)
        right = load_block(c, (0, 0), c.shape)
        state = state * .5 + left.cast(dtype) @ right
    store_block(out, (0, 0), state)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeTerminalStateEpilogueTests(unittest.TestCase):
    def test_repacked_operands_do_not_overwrite_donated_state(self):
        import numpy as np
        from aks import bfloat16_dtype, jit
        from aks.runtime import Compiler
        from aks import region_epilogue
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'terminal-state-lifetime'
        compiler = Compiler(cache_dir=root)
        rng = np.random.default_rng(31103161)
        selected = []
        original = region_epilogue.terminal_state_destinations
        def observe(*args, **kwargs):
            result = original(*args, **kwargs)
            selected.extend(result)
            return result
        for backend in ('llvm', 'c'):
            for dtype in ('f32', 'bf16'):
                storage = bfloat16_dtype() if dtype == 'bf16' else np.dtype('f4')
                for m, n, k in ((17, 33, 65), (32, 64, 128)):
                    a = rng.normal(0, .1, (m, n)).astype('f4')
                    b = rng.normal(0, .1, (m, k)).astype('f4')
                    c = rng.normal(0, .1, (k, n)).astype(storage)
                    output = np.empty_like(a)
                    count = np.array(0, 'i4')
                    with patch.object(region_epilogue, 'terminal_state_destinations', observe), \
                         jit(residual_matrix, compiler=compiler, backend=backend) as fn:
                        with fn.prepare(a, b, c, output, count, dtype=dtype) as call:
                            for steps in (0, 1, 3, 1):
                                count[...] = steps
                                a[...] = rng.normal(0, .1, a.shape)
                                expected = a.astype('f8')
                                for i in range(steps):
                                    left = (b * np.float32(1 + i * .125)).astype(storage).astype('f8')
                                    expected = expected * .5 + left @ c.astype('f8')
                                call()
                                np.testing.assert_allclose(output, expected, rtol=2e-5, atol=3e-6)
        self.assertTrue(selected, 'test must exercise actual terminal state donation')


if __name__ == '__main__':
    unittest.main()
