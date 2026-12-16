import copy
from dataclasses import FrozenInstanceError, asdict, replace
import pickle
import unittest

from aks import Target
from aks.runtime import Executable


class TargetChecks(unittest.TestCase):
    def test_require_normalizes_duplicates_and_preserves_error(self):
        target = Target('fixture', features=('sve', 'sme', 'sve'), sve_bits=512)
        self.assertEqual(target.features, ('sme', 'sve'))
        for required in ((), ('sve',), ('sme', 'sve', 'sme')):
            self.assertIsNone(target.require(*required))
        with self.assertRaisesRegex(ValueError, 'missing capabilities: a, z$'):
            target.require('z', 'sve', 'a', 'z')
        with self.assertRaises(FrozenInstanceError):
            target.features = ()

    def test_derived_set_does_not_change_serialized_contract(self):
        target = Target('fixture', features=('sve',), sve_bits=512)
        self.assertNotIn('_feature_set', asdict(target))
        self.assertEqual(set(target.to_dict()), set(asdict(target)))
        for duplicate in (copy.copy(target), copy.deepcopy(target), pickle.loads(pickle.dumps(target))):
            self.assertEqual(duplicate, target)
            self.assertEqual(hash(duplicate), hash(target))
            duplicate.require('sve')
        changed = replace(target, features=(), sve_bits=None)
        with self.assertRaises(ValueError): changed.require('sve')

    def test_mutable_executable_requirements_still_checked_each_time(self):
        executable = object.__new__(Executable)
        executable._resolver = None
        requirements = {'features': ['sve'], 'sve_bits': 512}
        executable.metadata = {'metadata': {'target': requirements}}
        target = Target('fixture', features=('sve',), sve_bits=512)
        executable._check_target(target)
        requirements['features'].append('sme')
        with self.assertRaisesRegex(ValueError, 'missing capabilities: sme'):
            executable._check_target(target)
        requirements['features'].pop()
        requirements['sve_bits'] = 256
        with self.assertRaisesRegex(ValueError, 'sve_bits differs'):
            executable._check_target(target)


if __name__ == '__main__': unittest.main()
