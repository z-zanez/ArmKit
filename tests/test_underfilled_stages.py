"""Regression checks for changing stage occupancy on a persistent pool."""
import os
import tempfile
import unittest

import numpy as np

from aks import Kernel, input_tensor
from aks.pool import NativePool
from aks.runtime import Compiler


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativeUnderfilledStageTests(unittest.TestCase):
    def test_narrow_wide_caller_and_graph_transitions(self):
        workers = int(os.environ.get('AKS_OCCUPANCY_WORKERS', '4'))
        if len(os.sched_getaffinity(0)) < workers:
            self.skipTest('insufficient allocated CPUs')
        with tempfile.TemporaryDirectory() as directory:
            compiler = Compiler(cache_dir=directory)
            x = input_tensor('x', (127,))
            for backend in ('c', 'llvm'):
                executable = compiler.build(Kernel('occupancy_transition', x + 1), backend=backend)
                with NativePool(workers, compiler=compiler) as pool:
                    identities = pool.workers
                    source = np.zeros(127, dtype=np.float32)
                    calls = [executable.prepare(x=source) for _ in range(2 * workers + 1)]
                    for policy in ('static', 'dynamic'):
                        stages = [calls[:n] for n in (1, 0, 2*workers+1, 2, workers, 1, 0, 3)]
                        policies = [policy] * len(stages)
                        policies[5] = 'caller'
                        plan = pool.prepare_stages(stages, policies=policies)
                        narrow = pool.prepare_stages([calls[:1]], policies=[policy])
                        graph = pool.prepare_graph(calls, policy='ready')
                        for step in range(24):
                            source[:] = step
                            narrow()
                            graph()
                            plan()
                            for call in calls:
                                np.testing.assert_array_equal(call.outputs[0], source + 1)
                        with pool.trace() as trace:
                            plan()
                        self.assertEqual(len(trace.records), sum(map(len, stages)))
                        self.assertEqual(sorted(r['task'] for r in trace.records),
                                         list(range(sum(map(len, stages)))))
                    self.assertEqual(pool.workers, identities)


if __name__ == '__main__':
    unittest.main()
