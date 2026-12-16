"""Structural admission stays independent of shape-specific profiling."""
from types import SimpleNamespace
import unittest

from aks import Kernel, input_tensor
from aks.caller_companion import _uniform_companion, prepared_companion, exported_companion
from aks.parallel import PreparedLaunch
from aks.runtime import PreparedCall


def kernel(size, kind='affine', dtype='f32'):
    x = input_tensor('x', (size,), dtype)
    value = x * 0.5 + 1 if kind == 'affine' else (x * x + 1).sqrt() if kind == 'root' else x
    return Kernel('companion_fixture', value)


class CallerCompanionTests(unittest.TestCase):
    def test_uniform_cost_and_worker_boundary(self):
        for workers in (2, 4, 8, 16, 32):
            for multiplicity in (1, 2):
                children = (kernel(1024),) * (workers * multiplicity)
                self.assertTrue(_uniform_companion(children, kernel(128 * multiplicity), workers))
                self.assertFalse(_uniform_companion(children, kernel(128 * multiplicity + 1), workers))
        self.assertFalse(_uniform_companion((kernel(1024),), kernel(1), 1))
        self.assertFalse(_uniform_companion((), kernel(1), 4))
        self.assertFalse(_uniform_companion((kernel(1024),) * 3, kernel(1), 2))

    def test_heterogeneous_or_unsupported_work(self):
        self.assertFalse(_uniform_companion((kernel(1024), kernel(1025)), kernel(1), 2))
        self.assertFalse(_uniform_companion((kernel(1024),) * 2, kernel(1, 'root'), 2))
        self.assertFalse(_uniform_companion((kernel(1024, 'view'),) * 2, kernel(1, 'view'), 2))
        self.assertFalse(_uniform_companion((kernel(1024, dtype='f64'),) * 2, kernel(1, dtype='f64'), 2))

    def test_prepared_structure(self):
        launch = PreparedLaunch.__new__(PreparedLaunch)
        launch._guard = SimpleNamespace(executable=SimpleNamespace(children=(SimpleNamespace(kernel=kernel(1024)),) * 2))
        launch._batch = SimpleNamespace(_tasks=(object(), object()))
        launch._policy_value = 0
        tail = PreparedCall.__new__(PreparedCall)
        tail._executable = SimpleNamespace(kernel=kernel(128))
        self.assertTrue(prepared_companion((launch, tail), 2))
        self.assertFalse(prepared_companion((tail, launch), 2))
        self.assertFalse(prepared_companion((launch,), 2))
        launch._policy_value = 1
        self.assertFalse(prepared_companion((launch, tail), 2))
        launch._policy_value = 0
        launch._batch._native_stages = ()
        self.assertFalse(prepared_companion((launch, tail), 2))
        del launch._batch._native_stages
        launch._batch._tasks = (object(),)
        self.assertFalse(prepared_companion((launch, tail), 2))

    def test_export_structure_matches_prepared_rule(self):
        left = SimpleNamespace(manifest=dict(version=1, kind='parallel', children=['a', 'a']), _kernels={'a': kernel(1024)})
        right = SimpleNamespace(manifest=dict(version=1, kind='serial', children=['b']), kernel=kernel(128))
        bundle = SimpleNamespace(_operators=[left, right])
        operators = [dict(stages=[dict(count=2, policy=0)]), dict(stages=[dict(count=1, policy=2)])]
        calls = [dict(operator=0), dict(operator=1)]
        group = dict(policy=1, pieces=[dict(call=0, first=0, count=2, policy=0), dict(call=1, first=0, count=1, policy=2)])
        self.assertTrue(exported_companion(bundle, operators, calls, group, 2))
        right.kernel = kernel(129)
        self.assertFalse(exported_companion(bundle, operators, calls, group, 2))
        right.kernel = kernel(128)
        group['pieces'][0]['first'] = 1
        self.assertFalse(exported_companion(bundle, operators, calls, group, 2))
        group['pieces'][0]['first'] = 0
        operators[0]['stages'].append(dict(count=1, policy=0))
        self.assertFalse(exported_companion(bundle, operators, calls, group, 2))


if __name__ == '__main__':
    unittest.main()
