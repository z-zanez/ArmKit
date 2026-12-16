"""Private multi-consumer experiment; production canonicalization is unchanged."""
from unittest.mock import patch

from aks.shared_demand import propagate_shared_slices
from aks.view_demand import propagate_slices


def candidate():
    return patch('aks.view_demand.propagate_slices',
                 side_effect=lambda kernel: propagate_shared_slices(propagate_slices(kernel)))
