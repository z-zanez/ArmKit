from types import SimpleNamespace
import unittest
from aks import Kernel, input_tensor
from aks.caller_participant import _uniform, prepared_participants, exported_participants
from aks.parallel import PreparedLaunch
from aks.runtime import PreparedCall


def kernel(size=1024, kind='affine', dtype='f32'):
    x = input_tensor('x', (size,), dtype)
    value = x * .5 + 1 if kind == 'affine' else x.abs().sum(order='reassociated') if kind == 'reduce' else x
    return Kernel('uniform_fixture', value)


def launch(workers=4, chunks=1):
    call = PreparedLaunch.__new__(PreparedLaunch)
    call._guard = SimpleNamespace(executable=SimpleNamespace(children=tuple(SimpleNamespace(kernel=kernel())
                                 for _ in range(workers * chunks))))
    call._batch = SimpleNamespace(_tasks=(object(),) * (workers * chunks))
    call._policy_value = 0
    return call


class ParticipantTests(unittest.TestCase):
    def test_compatible_pool_header(self):
        from pathlib import Path
        from aks import bundle
        from aks.runtime import file_hash
        self.assertTrue(bundle._compatible_pool_header('c701acb17ed2dd3c7c42d01f793b603db23db1dc7a8a2a07cfbc49248614c705'))
        self.assertTrue(bundle._compatible_pool_header(file_hash(Path(bundle.__file__).parent / 'native/pool.h')))
        for unknown in (None, '', '0' * 64, 'c701acb17ed2dd3c7c42d01f793b603db23db1dc7a8a2a07cfbc49248614c704'):
            self.assertFalse(bundle._compatible_pool_header(unknown))

    def test_uniformity_not_shape_table(self):
        for workers in (2, 3, 4, 8, 16, 32):
            for chunks in (1, 2, 3):
                for size in (7, 511, 4097, 77777):
                    for kind in ('affine', 'reduce'):
                        self.assertTrue(_uniform((kernel(size, kind),) * (workers * chunks), workers))
        self.assertFalse(_uniform((kernel(),), 1))
        self.assertFalse(_uniform((kernel(),) * 3, 2))
        self.assertFalse(_uniform((kernel(), kernel(1025)), 2))
        self.assertFalse(_uniform((kernel(), kernel(kind='reduce')), 2))
        self.assertFalse(_uniform((kernel(dtype='f64'),) * 2, 2))
        self.assertFalse(_uniform((kernel(kind='view'),) * 2, 2))

    def test_existing_caller_boundaries(self):
        prefix, tail = launch(), PreparedCall.__new__(PreparedCall)
        stages = ((prefix,), (tail,))
        self.assertEqual(prepared_participants(stages, ('caller', 'caller'), 4), {id(prefix)})
        self.assertFalse(prepared_participants(((prefix,),), ('caller',), 4))
        self.assertFalse(prepared_participants(stages, ('dynamic', 'caller'), 4))
        self.assertFalse(prepared_participants(((prefix,), (launch(),)), ('caller', 'caller'), 4))
        other = launch()
        self.assertFalse(prepared_participants(((other,), *stages), ('caller',) * 3, 4))
        self.assertEqual(prepared_participants(((tail,), *stages), ('caller',) * 3, 4), {id(prefix)})
        prefix._policy_value = 1
        self.assertFalse(prepared_participants(stages, ('caller', 'caller'), 4))
        prefix._policy_value = 0
        prefix._batch._native_stages = ()
        self.assertFalse(prepared_participants(stages, ('caller', 'caller'), 4))

    def test_export_matches_managed_selection(self):
        op = SimpleNamespace(manifest=dict(version=1, kind='parallel', children=['k'] * 4), _kernels={'k': kernel()})
        serial = SimpleNamespace(manifest=dict(version=1, kind='serial', children=['tail']))
        bundle = SimpleNamespace(_operators=[op, serial])
        operators = [dict(stages=[dict(policy=0, count=4)]), dict(stages=[dict(policy=2, count=1)])]
        calls = [dict(operator=0), dict(operator=1)]
        first = dict(policy=0, pieces=[dict(call=0, first=0, count=4, policy=0)])
        tail = dict(policy=2, pieces=[dict(call=1, first=0, count=1, policy=2)])
        self.assertEqual(exported_participants(bundle, operators, calls, [first, tail], 4), {0})
        self.assertFalse(exported_participants(bundle, operators, calls, [first], 4))
        self.assertFalse(exported_participants(bundle, operators, calls, [first, first, tail], 4))
        self.assertEqual(exported_participants(bundle, operators, calls, [tail, first, tail], 4), {1})
        serial.manifest['kind'] = 'parallel'
        self.assertFalse(exported_participants(bundle, operators, calls, [first, tail], 4))
        self.assertFalse(exported_participants(bundle, operators, calls, [tail, first, tail], 4))
        serial.manifest['kind'] = 'serial'
        tail['pieces'][0]['count'] = 2
        self.assertFalse(exported_participants(bundle, operators, calls, [first, tail], 4))
        tail['pieces'][0]['count'] = 1
        first['pieces'][0]['count'] = 3
        self.assertFalse(exported_participants(bundle, operators, calls, [first, tail], 4))


if __name__ == '__main__':
    unittest.main()
