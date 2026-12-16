import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, TuningConfig, input_tensor, tune
import test_tuning as tuning_tests


class TuningGuardTests(unittest.TestCase):
    def setUp(self):
        self.fixture = tuning_tests.TuningTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_changed_target_aborts(self):
        fixture = self.fixture
        with patch('aks.tuning.Target.host', side_effect=[fixture.target, Target('different')]):
            with self.assertRaisesRegex(RuntimeError, 'target or CPU'):
                fixture.run_tune()

    def test_changed_affinity_aborts_without_widening(self):
        with patch('aks.tuning.os.sched_getaffinity', create=True, side_effect=[{0}, {0}, {1}]):
            with self.assertRaisesRegex(RuntimeError, 'target or CPU'):
                self.fixture.run_tune()

    def test_build_error_is_not_silently_pruned(self):
        with patch.object(self.fixture.compiler, 'build', side_effect=RuntimeError('compiler failure')):
            with self.assertRaisesRegex(RuntimeError, 'compiler failure'):
                self.fixture.run_tune()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeGenericTuningTests(unittest.TestCase):
    def test_strided_multioutput_integer_and_empty_kernels(self):
        from aks.runtime import Compiler
        compiler, target = Compiler(), Target.host()
        for backend in ('llvm', 'c'):
            configs = tuple(TuningConfig(Schedule(matrix_engine='sve',
                tile=(1, target.sve_bits // 32 * vectors, 1)), backend) for vectors in (2, 4))
            for dtype in ('f32', 'i32'):
                for rows in (0, 3):
                    base = np.arange(rows * 17, dtype='f4' if dtype == 'f32' else 'i4').reshape(rows, 17)
                    array = base[:, ::-1]
                    x = input_tensor('x', array.shape, dtype)
                    kernel = Kernel('generic_tune', (x * 2, x + 3))
                    result = tune(kernel, {'x': array}, configs, compiler=compiler, target=target,
                                  reference=(array * 2, array + 3), rtol=0, atol=0,
                                  environment={'memory': 'caller-default-first-touch'},
                                  rounds=4, repetitions=2, max_seconds=300)
                    outputs = result.call()
                    np.testing.assert_array_equal(outputs[0], array * 2)
                    np.testing.assert_array_equal(outputs[1], array + 3)


if __name__ == '__main__': unittest.main()
