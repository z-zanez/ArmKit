"""Restrict reverse reads to complete single-pass demand, preserving forward guards."""
from contextlib import contextmanager
from unittest.mock import patch

from aks.arm import ArmVectorLowerer
from read_demand_reference import single_pass_views
import reverse_read_candidate as reverse
from reverse_read_versioning_candidate import candidate as versioned


@contextmanager
def candidate():
    eligible, ordinary_load = reverse.eligible, reverse.ordinary_load
    demands = {}

    def single_pass(lowerer, node, axis):
        if not eligible(lowerer, node, axis):
            return False
        if lowerer.kernel not in demands:
            demands[lowerer.kernel] = frozenset(single_pass_views(lowerer.kernel))
        return node in demands[lowerer.kernel]

    def forward_load(*args, **kwargs):
        # Packing may be bypassed for either direction, but the non-reverse
        # branch must retain the original unit-stride typed-load condition.
        with patch.object(ArmVectorLowerer, 'direct_read_view', reverse.ordinary_read):
            return ordinary_load(*args, **kwargs)

    with patch.object(reverse, 'eligible', single_pass), \
            patch.object(reverse, 'ordinary_load', forward_load), versioned():
        yield
