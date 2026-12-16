import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import CpuTopology, FunctionBundle, jit
from aks.runtime import Compiler


def product(a, b):
    return a @ b


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm required')
class DomainTests(unittest.TestCase):
    def test_unmarked_launch_order_and_export(self):
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'unmarked-domain'
        compiler = Compiler(cache_dir=root / 'cache')
        cpus = CpuTopology.host().select(2, policy='single-numa')
        original = os.sched_getaffinity(0)
        os.sched_setaffinity(0, cpus)
        try:
            for backend in ('c', 'llvm'):
                for order in ((1, 8), (8, 1)):
                    a = np.ones((16, 16), 'f4')
                    b = np.ones((16, 16), 'f4')
                    with jit(product, compiler=compiler, backend=backend) as fn:
                        owner = None
                        for size in order:
                            compiled = fn[size].compile(a, b)
                            self.assertEqual(fn.resources.workers, 2)
                            output = np.zeros((size, 16, 16), 'f4')
                            with compiled.prepare(a, b, outputs=output) as call:
                                if owner is None:
                                    owner = fn.pool
                                self.assertIs(fn.pool, owner)
                                self.assertEqual(tuple(fn.pool.cpus), tuple(cpus))
                                call()
                                np.testing.assert_array_equal(output, 16)
                                a *= 2
                                call()
                                np.testing.assert_array_equal(output, 32)
                                a *= .5
                            path = compiled.export(root / f'{backend}-{order[0]}-{size}')
                            with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('recompiled')):
                                with FunctionBundle(path).load(pool=owner) as loaded:
                                    result = loaded(a, b)
                            np.testing.assert_array_equal(result, np.full(output.shape, 16, 'f4'))
                            print('UNMARKED_DOMAIN_PASS', backend, order, size, flush=True)
        finally:
            os.sched_setaffinity(0, original)
