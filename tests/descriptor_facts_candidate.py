"""Validated preceding lowering, retained only as an experiment control."""
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def previous():
    with patch('aks.descriptor_facts.specialize_reads', lambda body, access_guard=None:body):
        yield
