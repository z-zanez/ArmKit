import os
import unittest
from pathlib import Path

import numpy as np

from aks import Kernel, Schedule, Target, arange, input_tensor
from aks.runtime import Compiler
from aks.testing import guarded_empty


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires native SVE')
class ContiguousScatterTests(unittest.TestCase):
    def test_partial_runs_and_signed_wrap(self):
        base = input_tensor('base', (97,), 'f32')
        values = input_tensor('updates', (37,), 'f32')
        first = input_tensor('first', (), 'i32')
        indices = first + arange(37)
        graph = Kernel('update_run', base.scatter(indices,values))
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']))
        original = np.arange(97,dtype='f4')
        updates = -np.arange(1,38,dtype='f4')
        for backend in ('c','llvm'):
            kernel = compiler.build(graph,backend=backend,target=Target.host(),
                                    schedule=Schedule(matrix_engine='sve',tile=(1,32,1)))
            work = guarded_empty(kernel.workspace_bytes,'u1')
            output = guarded_empty((97,),'f4')
            for offset in (-2**31,-38,-36,-17,-1,0,1,60,61,95,96,97,2**31-17,2**31-1):
                with self.subTest(backend=backend,offset=offset):
                    expected = original.copy()
                    for i,v in enumerate(updates):
                        dst = (offset+i+2**31) % 2**32 - 2**31
                        if 0 <= dst < len(expected):
                            expected[dst] = v
                    kernel(base=original,updates=updates,first=np.array(offset,'i4'),
                           outputs=(output.array,),workspace=work.array)
                    np.testing.assert_array_equal(output.array,expected)
                    output.check()
                    work.check()
