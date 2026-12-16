"""Experimental consumer of generic read-demand analysis; no public switch."""
from contextlib import contextmanager
from unittest.mock import patch

from aks.arm import ArmVectorLowerer
from read_demand_reference import single_pass_views


_init = ArmVectorLowerer.__init__


def initialize(self, kernel, schedule, lanes):
    _init(self, kernel, schedule, lanes)
    if schedule.matrix_engine == 'sve' and schedule.vector_loop == 'masked':
        self.direct_read_views = single_pass_views(kernel)


@contextmanager
def enabled():
    with patch.object(ArmVectorLowerer, '__init__', initialize):
        yield
