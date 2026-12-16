"""Enable only the internal reduction-demand candidate for paired controls."""
from functools import partial
from unittest.mock import patch

from aks.view_demand import _region


def candidate():
    return patch('aks.view_demand._region', partial(_region, reductions=True))

