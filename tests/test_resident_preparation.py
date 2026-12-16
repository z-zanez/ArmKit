import unittest

from aks.logical_tile_selection import _resident_preparation_choice


def inspected(tile, *, calls, footprint, predicted, upper, matrix=10):
    return dict(status='inspected', tiles=dict(rows=tile),
                cost=dict(predicted_ns=predicted, upper_ns=upper),
                features=dict(demands={'compute:matrix_f32': (matrix, matrix)},
                              stages=[dict(role='prepare', invocations=calls),
                                      dict(role='compute', storage_access=dict(
                                          unresolved_accesses=0, accessed_bytes=footprint))]))


class ResidentPreparationTests(unittest.TestCase):
    def select(self, **changes):
        baseline = inspected(4, calls=4, footprint=120, predicted=100, upper=100)
        candidate = dict(calls=1, footprint=64, predicted=85, upper=110)
        candidate.update(changes)
        return _resident_preparation_choice([baseline, inspected(2, **candidate)],
                                            (('rows', 4),), 100)

    def test_lower_preparation_and_workspace_break_tie(self):
        self.assertEqual(self.select(), (('rows', 2),))

    def test_require_both_structural_and_cost_evidence(self):
        for change in (dict(calls=4), dict(footprint=110), dict(upper=116), dict(matrix=11)):
            with self.subTest(change=change):
                self.assertIsNone(self.select(**change))
