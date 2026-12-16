"""Experiment-only traversal selection, without a public schedule switch."""
from contextlib import contextmanager
from unittest.mock import patch

from aks.layout_traversal import lower_layout_reductions
from aks.layout_traversal import traversal_requirements
from aks import Target
from aks.sve_reduction import SVEReductionLowerer


_lower = SVEReductionLowerer.lower_default


def lower(self):
    if traversal_requirements(self.kernel) is None or self.region_plan or self.buffer_refs:
        return _lower(self)
    fallback = _lower(self)
    target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=self.lanes*32)
    alternate = SVEReductionLowerer(self.kernel, self.schedule, target)
    alternate.counter = self.counter
    result = lower_layout_reductions(alternate, fallback)
    return fallback if result is None else result


@contextmanager
def enabled():
    with patch.object(SVEReductionLowerer, 'lower', lower):
        yield


@contextmanager
def previous():
    with patch('aks.layout_traversal.optimize_lowering', side_effect=lambda lowerer, fallback: fallback()):
        yield
