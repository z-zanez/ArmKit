"""Representation production/read capacities, not traffic or latency predictions."""
from dataclasses import dataclass
from math import prod

import numpy as np


@dataclass(frozen=True)
class RepresentationWork:
    materialized_bytes: int
    preparation_bytes: int | None
    preparation_executions: int | None
    consumer_read_capacity: int | None = None

    @property
    def production_bytes(self):
        if self.preparation_bytes is None:
            return None
        return self.materialized_bytes + self.preparation_bytes

    def to_dict(self):
        return dict(version=1, materialized_bytes=self.materialized_bytes,
                    preparation_bytes=self.preparation_bytes,
                    preparation_executions=self.preparation_executions,
                    production_bytes=self.production_bytes,
                    consumer_read_capacity=self.consumer_read_capacity,
                    read_scope='scheduled-body-read-capacity-upper-bound; not physical traffic',
                    scope='intermediate-payload-and-active-preparation-capacity')


def representation_work(plan, preparation=None, *, shared=False):
    """Count each produced private tensor and each active setup buffer instance.

    Setup capacity includes padding, not measured store instructions. Scheduled
    consumer reads have a separate bound; cache behavior and latency are unknown.
    The existing preflight proves activity, write epochs, effects and sharing.
    Counts describe the current binding; runtime fallbacks remain unchanged.
    """
    materialized = sum(prod(plan.kernel.nodes[i].shape) *
                       np.dtype(plan.kernel.nodes[i].dtype.numpy_name).itemsize
                       for i in plan.intermediate_ids)
    if (preparation is None or len(preparation.calls) != len(plan.stages)
            or {i for i, _ in preparation.programs} != set(range(len(plan.stages)))):
        return RepresentationWork(materialized, None, None)
    active = {(i, j): region.size for i, call in enumerate(preparation.calls)
              for j, region in enumerate(call.regions) if region.active and not region.unused and region.size}
    sizes = dict(active)
    if shared:
        for group in preparation.layout.groups:
            for consumer in group.consumers:
                if consumer not in sizes or sizes[consumer] != group.size:
                    raise ValueError('shared preparation differs from active production facts')
                del sizes[consumer]
        volume = sum(sizes.values()) + sum(group.size for group in preparation.layout.groups)
        executions = len(sizes) + len(preparation.layout.groups)
    else:
        volume, executions = sum(sizes.values()), len(sizes)
    reads = None
    bindings = getattr(preparation, 'bindings', ())
    if len(bindings) == len(plan.stages):
        from .scheduled_reads import scheduled_read_capacity
        values = [scheduled_read_capacity(program, *bindings[i], target=plan.target)
                  for i, (program, _) in preparation.programs]
        if all(value is not None for value in values):
            reads = sum(values)
    return RepresentationWork(materialized, volume, executions, reads)


def select_representation_alternatives(rows, workspace_limit):
    """Retain memory, production and read-capacity tradeoffs, at most three.

    Unknown facts cannot dominate known bounds. Added alternatives must fit the
    complete workspace budget and improve production/setup count or read capacity.
    Whole-call tuning, not this resource vector, selects runtime speed.
    """
    if not rows:
        return ()
    original = min(range(len(rows)), key=lambda i: (rows[i]['estimate']['workspace_bytes'],
                    -rows[i]['saved_preparation_executions']))
    selected = [rows[original]]
    known = [i for i, row in enumerate(rows)
             if row['estimate']['workspace_bytes'] <= workspace_limit
             and row['representation_work']['production_bytes'] is not None]
    base = rows[original]['representation_work']
    if not known or base['production_bytes'] is None:
        return tuple(selected)
    key = lambda i: (rows[i]['representation_work']['production_bytes'],
                     rows[i]['representation_work']['preparation_executions'],
                     rows[i]['estimate']['workspace_bytes'], i)
    alternative = min(known, key=key)
    if key(alternative)[:2] < key(original)[:2]:
        selected.append(rows[alternative])
    read_known = [i for i in known
                  if rows[i]['representation_work'].get('consumer_read_capacity') is not None]
    selected_reads = [row['representation_work'].get('consumer_read_capacity') for row in selected]
    if read_known and all(value is not None for value in selected_reads):
        read_key = lambda i: (rows[i]['representation_work']['consumer_read_capacity'], *key(i))
        candidate = min(read_known, key=read_key)
        if read_key(candidate)[0] < min(selected_reads):
            selected.append(rows[candidate])
    return tuple(selected)
