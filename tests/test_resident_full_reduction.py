import unittest

from aks.logical_tile_selection import _resident_full_reduction


class ResidentReductionTests(unittest.TestCase):
    def select(self, *, size=48, trips=(1,), stores=1, predicted=110, upper=110):
        anchor = (('rows', 16),)
        def row(rows, size, stores, predicted, upper):
            return dict(status='inspected', tiles={'rows': rows},
                        cost=dict(predicted_ns=predicted, upper_ns=upper,
                                  components={'compute:za_store': (0, stores)}),
                        features={'storage': {'private_reservation_bytes': size}})
        rows = [row(16, 120, 8, 100, 116), row(32, size, stores, predicted, upper)]
        screening = {'records': [
            dict(status='profiled', tiles=r['tiles'], reduction_trips=counts)
            for r, counts in zip(rows, [(4,), trips])]}
        return _resident_full_reduction(rows, screening, anchor, cache_bytes=64)

    def test_one_trip_resident_candidate(self):
        self.assertEqual(self.select(), (('rows', 32),))

    def test_only_disambiguate_supported_costs(self):
        for change in [dict(size=72), dict(trips=(2,)), dict(stores=8),
                       dict(predicted=None), dict(upper=117), dict(predicted=100)]:
            with self.subTest(change=change):
                self.assertIsNone(self.select(**change))
