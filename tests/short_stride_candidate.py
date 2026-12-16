"""Private whole-program candidate; the preceding optimized path stays intact."""
from contextlib import contextmanager
from unittest.mock import patch

from aks.layout_traversal import contiguous_lowering, traversal_requirements, lower_layout_reductions
from reduction_demand_candidate import candidate as demand_candidate


def lower(original, fallback_lowering):
    fallback = contiguous_lowering(original, fallback_lowering)
    if (original.region_plan or original.buffer_refs or original.schedule.vector_loop != 'masked'
            or traversal_requirements(original.kernel, stride_limit=4) is None):
        return fallback
    alternate = type(original)(original.kernel, original.schedule, original.target)
    alternate.counter = original.counter
    program = lower_layout_reductions(alternate, fallback, stride_limit=4)
    original.counter = alternate.counter
    return fallback if program is None else program


def traversal():
    return patch('aks.layout_traversal.optimize_lowering', lower)


def previous():
    return patch('aks.layout_traversal.optimize_lowering', contiguous_lowering)


@contextmanager
def combined():
    with demand_candidate(), traversal():
        yield
