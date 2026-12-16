"""Select reverse reads once while retaining the finalized ordinary call."""
from contextlib import contextmanager
from itertools import islice
from unittest.mock import patch

from aks import arm
from aks.access_analysis import AccessAnalysis
from aks.guarded_program import guarded_program
from read_demand_reference import single_pass_views


def lower_entry(ordinary, lowerer_type, kernel, schedule, target, *, legacy_pointwise=False, block_plan=None):
    captured = []

    class Capture(lowerer_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured.append(self)

    fallback = ordinary(Capture, kernel, schedule, target,
                        legacy_pointwise=legacy_pointwise, block_plan=block_plan)
    original = captured[0]
    if (schedule.matrix_engine != 'sve' or schedule.vector_loop != 'masked'
            or getattr(original, 'dot', None) is not None or original.region_plan or original.buffer_refs):
        return fallback

    def flatten(block):
        for ins in block:
            yield ins
            yield from flatten(ins.body)

    if len(tuple(islice(flatten(fallback.setup + fallback.body), 1025))) > 1024:
        return fallback
    demands, analysis = frozenset(single_pass_views(original.kernel)), AccessAnalysis()
    selected, requirements, eligible_reads = set(), set(), set()
    for node, axis in original.packed_views:
        if node not in demands or axis < 0 or node.shape[axis] <= 1:
            continue
        view = analysis.view(node)
        if view is None or view.axes[axis].constant or abs(view.axes[axis].multiplier) != 1:
            continue
        fact = view.axes[axis]
        leaf, _ = original.view(node)
        requirements.add((original.strides[leaf] + fact.input_axis, fact.multiplier))
        selected.add(node)
        eligible_reads.add((node, axis))
    if not requirements or len(requirements) > 2:
        return fallback
    # A view read along another vector axis must not silently bypass its pack.
    if any(node in selected and (node, axis) not in eligible_reads
           for node, axis in original.packed_views):
        return fallback
    guard = []
    dense, reversed_view = original.const(guard, True, 'bool'), original.const(guard, False, 'bool')
    for slot, step in sorted(requirements):
        stride = original.emit(guard, 'stride', 'i64', slot=slot)
        forward = original.binary(guard, 'eq', stride, original.const(guard, step), 'bool')
        backward = original.binary(guard, 'eq', stride, original.const(guard, -step), 'bool')
        valid = original.emit(guard, 'logical_or', 'bool', forward, backward)
        dense = original.emit(guard, 'logical_and', 'bool', dense, valid)
        reversed_view = original.emit(guard, 'logical_or', 'bool', reversed_view, backward)
    condition = original.emit(guard, 'logical_and', 'bool', dense, reversed_view)
    opposite = original.emit(guard, 'logical_not', 'bool', condition)
    alternate = lowerer_type(kernel, schedule, target)
    alternate.block_plan = block_plan
    alternate.counter = original.counter
    alternate.direct_read_views = frozenset(selected)
    direct = alternate.lower()
    return guarded_program(fallback, direct, guard, condition, opposite)


@contextmanager
def candidate():
    ordinary = arm._lower_pointwise_reads
    def lowering(*args, **kwargs):
        return lower_entry(ordinary, *args, **kwargs)
    with patch.object(arm, '_lower_pointwise_reads', lowering):
        yield
