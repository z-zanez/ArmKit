"""Preceding physical-view analysis without computed-view canonicalization."""
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def previous():
    with patch('aks.bound_expression.bind_expression', return_value=None):
        yield
