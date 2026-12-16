"""Default region tiling covers both orientations without changing K order."""
from dataclasses import replace
import os
from pathlib import Path
import unittest

from aks import Kernel, for_loop, input_tensor
from aks.block_planner import plan
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.schedule import Schedule
from test_auto_schedule import TARGET


def product(m, k, n, dtype, batch=()):
    a = input_tensor('a', (*batch, m, k), dtype)
    b = input_tensor('b', (*batch, k, n), dtype)
    state = input_tensor('state', (*batch, m, n), 'i32' if dtype == 'i8' else 'f32')
    return Kernel('region_geometry', for_loop(3, state,
        lambda i, acc, x, y: acc + x @ y, captures=(a, b)))


def planned_geometry(graph, target):
    result = plan(graph, Schedule(matrix_engine='sme'), target)
    choices = [choice for region in result.regions for choice in region.matrices]
    assert len(choices) == 1
    return choices[0].tile[:2]


class RegionGeometryTests(unittest.TestCase):
    def test_both_orientations_and_stable_ties(self):
        for bits in (128, 256, 512):
            target = replace(TARGET, sme_bits=bits)
            lanes = bits // 32
            for dtype in ('f32', 'f16', 'bf16', 'i8'):
                for m, n, expected in ((4, 1, (4, 1)), (2, 1, (2, 1)),
                        (1, 4, (1, 4)), (1, 2, (1, 2)), (2, 2, (2, 2)),
                        (1, 1, (1, 1))):
                    value = product(m*lanes, 33, n*lanes, dtype)
                    self.assertEqual(planned_geometry(value, target),
                                     tuple(d*lanes for d in expected))

    def test_tall_tail_and_batched_products_lower_for_both_backends(self):
        from llvmlite import binding
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            for batch in ((), (2,)):
                value = product(64, 33, 65, dtype, batch)
                tile = (*planned_geometry(value, TARGET), 32)
                self.assertEqual(tile[:2], (64, 16))
                schedule = Schedule(matrix_engine='sme', tile=tile,
                    workspace_reuse=True, state_rotation=True,
                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                lowered = lower_sme(value, schedule, TARGET)
                ArmCEmitter().emit(lowered)
                binding.parse_assembly(ArmLLVMEmitter().emit(lowered)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 compute job required')
class NativeRegionGeometryTests(unittest.TestCase):
    def test_tall_defaults_batched_tails_guards_and_fresh_inputs(self):
        import numpy as np
        from aks import bfloat16_dtype
        from aks.auto_schedule import _default_schedule
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'geometry')
        rng = np.random.default_rng(241201)
        for backend in ('llvm', 'c'):
            for dtype in ('f32', 'f16', 'bf16', 'i8'):
                numpy = {'f32': 'f4', 'f16': 'f2', 'i8': 'i1'}.get(dtype)
                if dtype == 'bf16': numpy = bfloat16_dtype()
                for batch in ((), (2,)):
                    for m, k, n in ((32, 19, 15), (64, 33, 65)):
                        graph = product(m, k, n, dtype, batch)
                        schedule = _default_schedule(graph, compiler=compiler, target=TARGET, backend=backend)
                        self.assertEqual(planned_geometry(graph, TARGET), (m, 16))
                        exe = compiler.build(graph, backend=backend, schedule=schedule, target=TARGET)
                        guard = np.full(exe.workspace_bytes + 128, 165, 'u1')
                        for _ in range(2):
                            def values(shape):
                                return (rng.integers(-3, 4, shape) if dtype == 'i8'
                                        else rng.normal(0, .1, shape)).astype(numpy)
                            a, b = values((*batch, m, k)), values((*batch, k, n))
                            state = np.zeros((*batch, m, n), 'i4' if dtype == 'i8' else 'f4')
                            got, = exe(a=a, b=b, state=state, workspace=guard[64:-64])
                            expected = 3 * (a.astype('f8') @ b.astype('f8'))
                            np.testing.assert_allclose(got, expected, rtol=.005, atol=3e-6)
                            np.testing.assert_array_equal(guard[:64], 165)
                            np.testing.assert_array_equal(guard[-64:], 165)


if __name__ == '__main__':
    unittest.main()
