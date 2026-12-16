"""Private-loop candidate; no user-visible optimization option."""
from contextlib import contextmanager
from unittest.mock import patch

from aks.lowering import Lowerer
from aks.access_versioning import version_affine_reads

_make_program = Lowerer.make_program


def make_program(self, body, setup=None, workspace_bytes=None, *, access_guard=None):
    if self.schedule.matrix_engine == 'sve' and not self.region_plan and not self.buffer_refs:
        body = version_affine_reads(self, body, access_guard=access_guard)
    with patch('aks.access_versioning.optimize_body',lambda lowerer,body,**kwargs:body):
        return _make_program(self, body, setup, workspace_bytes)


@contextmanager
def enabled():
    with patch.object(Lowerer, 'make_program', make_program):
        yield


@contextmanager
def previous():
    with patch('aks.access_versioning.optimize_body',lambda lowerer,body,**kwargs:body):
        yield
