import os
import unittest
from unittest.mock import patch

import numpy as np
from aks import Schedule, jit, input_tensor, kernel
from aks.arm import lower_sve
from aks.target import Target


def flux(field):
    rows, cols = field.shape[0] - 2, field.shape[1] - 2
    left = field[:rows,:cols] * field[1:rows+1,:cols]
    right = field[2:rows+2,:cols] + field[1:rows+1,1:cols+1]
    return left - right + field[2:rows+2,1:cols+1] * field[:rows,2:cols+2]


class AffineOverlapTests(unittest.TestCase):
    def test_asymmetric_reads_select_reuse(self):
        from aks import fp64_neighborhood as module
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        ir = kernel(flux).trace(input_tensor('field', (23, 99), 'f64'))
        emitted = []
        original = module.lower_neighborhood
        def record(*args):
            code = original(*args)
            if code is not None:
                emitted.append(code)
            return code
        with patch.object(module, 'private_l2_bytes', return_value=768 << 10), patch.object(module,'lower_neighborhood',side_effect=record):
            lower_sve(ir, Schedule(matrix_engine='sve',tile=(1,32,1)),target)
        self.assertTrue(emitted)

    @unittest.skipUnless(os.getenv('AKS_NATIVE_TESTS') == '1','requires LX2')
    def test_normal_entry_and_explicit_sve(self):
        field = np.random.default_rng(491).normal(size=(23,99))
        for backend in ('llvm', 'c'):
            for schedule in (None, Schedule(matrix_engine='sve',tile=(1,32,1))):
                with jit(flux, backend=backend, schedule=schedule) as compiled:
                    for arg in (field, field[:,::-1]):
                        np.testing.assert_array_equal(compiled(arg).view('u8'), flux(arg).view('u8'))
