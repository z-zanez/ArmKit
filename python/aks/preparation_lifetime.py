"""Address-free loop packing placement and per-submission storage accounting.

Adapters prove operand motion and write effects; this module neither binds
arrays nor compiles kernels. Unknown aliasing must be reported as a write.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class _PreparationUse:
    size: int
    moving: tuple
    written: tuple

    def __post_init__(self):
        if type(self.size) is not int or self.size < 0:
            raise ValueError('preparation size must be a nonnegative integer')
        if (type(self.moving) is not tuple or type(self.written) is not tuple or
                len(self.moving) != len(self.written) or
                any(type(v) is not bool for v in (*self.moving, *self.written))):
            raise ValueError('preparation effects require equally sized boolean tuples')


@dataclass(frozen=True)
class _PreparationCall:
    path: tuple
    trip_counts: tuple
    workspace_bytes: int
    regions: tuple

    def __post_init__(self):
        if (type(self.path) is not tuple or not self.path or
                any(type(v) is not int or v < 0 for v in self.path)):
            raise ValueError('preparation call path must contain nonnegative integers')
        if (type(self.trip_counts) is not tuple or
                any(type(v) is not int or v < 0 for v in self.trip_counts)):
            raise ValueError('preparation loop counts must be nonnegative integers')
        if type(self.workspace_bytes) is not int or self.workspace_bytes < 0:
            raise ValueError('preparation workspace must be a nonnegative integer')
        if (type(self.regions) is not tuple or
                any(type(r) is not _PreparationUse or len(r.moving) != len(self.trip_counts)
                    for r in self.regions)):
            raise ValueError('preparation regions must describe every enclosing loop')
        if sum(r.size for r in self.regions) > self.workspace_bytes:
            raise ValueError('preparation regions exceed call workspace')


@dataclass(frozen=True)
class _PreparationPlacement:
    path: tuple
    destinations: tuple
    offset: int


@dataclass(frozen=True)
class _PreparationLifetime:
    entries: tuple
    workspace_bytes: int
    hoisted_regions: int
    saved_preparation_executions: int


def _plan_preparation_lifetimes(calls):
    """Place each producer outside the outermost provably invariant loop.

    Reserve the complete consumer workspace for every transformed template,
    including unhoisted setup and compute scratch. Region adapters invoke this
    separately for independent workers and sum the resulting budgets.
    """
    entries, paths, cursor, hoisted, saved = [], set(), 0, 0, 0
    for call in calls:
        if type(call) is not _PreparationCall:
            raise TypeError('expected preparation call metadata')
        if call.path in paths:
            raise ValueError('duplicate preparation call path')
        paths.add(call.path)
        if not call.trip_counts or not all(call.trip_counts):
            continue
        total = math.prod(call.trip_counts)
        destinations = []
        for region in call.regions:
            destination, repeats = None, 1
            if region.size:
                for depth in reversed(range(len(call.trip_counts))):
                    if region.moving[depth] or region.written[depth]:
                        break
                    repeats *= call.trip_counts[depth]
                    if repeats > 1:
                        destination = depth
            destinations.append(destination)
            if destination is not None:
                hoisted += 1
                saved += total - math.prod(call.trip_counts[:destination])
        if any(d is not None for d in destinations):
            entries.append(_PreparationPlacement(call.path, tuple(destinations), cursor))
            cursor += (call.workspace_bytes + 63) // 64 * 64
    return _PreparationLifetime(tuple(entries), cursor, hoisted, saved)
