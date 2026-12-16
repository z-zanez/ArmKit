import unittest
from unittest.mock import patch
from pathlib import Path
import os
import numpy as np
from aks import Schedule
from aks import private_matrix_view
from aks.runtime import Compiler
from aks.testing import guarded_copy, guarded_empty
from aks import bfloat16_dtype
from test_private_matrix_view import graph


class CompactViewRegression(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_unaligned_and_crossing_bounds(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']))
        kernel = graph('bf16', 17, 32, half_state=True, transposed_right=True)
        schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32),
                            bf16_mode='sme-standard', workspace_reuse=True, state_rotation=True)
        data = guarded_copy(np.random.default_rng(12).normal(0, .03, (4,17,32)).astype('f4'))
        start, count = [guarded_copy(np.array(i, 'i4')) for i in (0, 1)]
        for backend in ('c','llvm'):
            with patch.object(private_matrix_view, 'plan', return_value=None):
                old = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
            new = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
            outputs = [guarded_empty(data.array.shape, bfloat16_dtype()) for _ in (old,new)]
            scratch = [guarded_empty(exe.workspace_bytes, 'u1') for exe in (old,new)]
            calls = [exe.prepare(x=data.array, offset=start.array, count=count.array,
                                 outputs=(out.array,), workspace=ws.array)
                     for exe,out,ws in zip((old,new),outputs,scratch)]
            for origin in (0, 1, 2, -3, 4*17*32-7, 2147483640):
                start.array[...] = origin
                for call in calls:
                    call()
                np.testing.assert_array_equal(outputs[0].array.view('u2'), outputs[1].array.view('u2'))
                for item in (data,start,count,*outputs,*scratch):
                    item.check()
