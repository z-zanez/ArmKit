"""Proven ordinary exp branches and public default-entry numerical contracts."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from test_sve_exp import accuracy_inputs, check_exp, instructions


def exponent(x):
    return x.exp()


def normalized(x):
    p = x.exp()
    return p / p.sum(1, keepdims=True)


class ExpGuardContracts(unittest.TestCase):
    def test_classification_includes_boundaries_and_all_float_classes(self):
        values = accuracy_inputs()
        with np.errstate(invalid='ignore'):
            ordinary = (values > -87) & (values < 87)
        np.testing.assert_array_equal(ordinary, (values.view('u4') & 0x7fffffff) < 0x42ae0000)
        for boundary in (np.float32(-87), np.float32(87)):
            points = np.array([np.nextafter(boundary, np.float32(-np.inf)), boundary,
                               np.nextafter(boundary, np.float32(np.inf))], 'f4')
            np.testing.assert_array_equal((points > -87) & (points < 87),
                                         (points.view('u4') & 0x7fffffff) < 0x42ae0000)

    def test_proven_fast_branch_has_no_input_masking(self):
        from aks.arm import SVEElementwiseLowerer
        from aks.sve_math import exp_f32
        for bits in (128, 256, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            graph = Kernel('guard', input_tensor('x', (bits // 32,)).exp())
            for independent in (False, True):
                lowerer = SVEElementwiseLowerer(graph,
                    Schedule(matrix_engine='sve', tile=(1, bits // 32, 1)), target)
                lowerer.independent_math_lanes = independent
                body = []
                exp_f32(lowerer, lowerer.value('vpred'), lowerer.value('vf32'), body)
                branch = body[-1]
                self.assertEqual(branch.op, 'if_values')
                fast = branch.body[branch.attrs['then_count']:]
                self.assertFalse(any(i.op == 'arm_select' for i in instructions(fast)))
                self.assertTrue(any(i.op == 'arm_integer_uge' for i in body))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeExpGuardContracts(unittest.TestCase):
    def test_default_entry_export_and_nan_payloads(self):
        from aks import jit, load_function
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'exp-guard-default'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(252508)
        nan_bits = np.array([0x7f800001, 0xff800001, 0x7fc12345, 0xffc12345], 'u4')
        for backend in ('llvm', 'c'):
            for shape in ((67,), (67, 1), (3, 67)):
                data = rng.uniform(-104, 89, shape).astype('f4')[::-1]
                data.flat[:4] = nan_bits.view('f4')
                with jit(exponent, compiler=compiler, backend=backend) as fn:
                    compiled = fn.compile(data)
                    out = guarded_empty(shape, 'f4')
                    with compiled.prepare(data, outputs=out.array) as call:
                        call()
                    out.check()
                    check_exp(out.array, data)
                    np.testing.assert_array_equal(out.array.view('u4').flat[:4], nan_bits | 0x00400000)
                    exported = compiled.export(root / (backend + '-' + 'x'.join(map(str, shape))))
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('recompiled')):
                        with load_function(exported) as loaded:
                            for _ in range(2):
                                data[:] = rng.uniform(-104, 89, shape)
                                check_exp(loaded(data), data)
            data = rng.uniform(-10, 10, (3, 67)).astype('f4')
            with jit(normalized, compiler=compiler, backend=backend) as fn:
                compiled = fn.compile(data)
                exported = compiled.export(root / (backend + '-normalized'))
                with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('recompiled')):
                    with load_function(exported) as loaded:
                        for _ in range(2):
                            data[:] = rng.uniform(-10, 10, data.shape)
                            p = np.exp(data.astype('f8'))
                            np.testing.assert_allclose(loaded(data), p / p.sum(1, keepdims=True), rtol=3e-6, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
