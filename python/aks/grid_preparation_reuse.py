"""Coalesce identical invocation-local preparations after physical lowering."""
from dataclasses import fields

from .ir import Kernel


def _key(record, program, extent):
    # Equal source values alone do not prove equal packed representations.
    # Compare the complete lowered IR and schedule as well as input bindings
    # and coordinate domains. This is deliberately conservative and independent
    # of either C or LLVM emission. NaNs or opaque unequal metadata decline reuse.
    return (Kernel('shared_value', record.value).digest, record.axes,
            record.iteration, record.trips, record.grid, record.bytes, extent,
            program.kernel.to_json(include_sources=False),
            tuple(getattr(program, field.name) for field in fields(program)
                  if field.name != 'kernel' and field.compare))


def relocate(records, ranges, schedule, target, *, enabled):
    """Return shared offsets; mark aliases only after identical producer proof."""
    from .grid_shared_packing import producer
    by_base = {record.base: record for record in records}
    representatives, offsets, size = [], {}, 0
    for begin, end in ranges:
        record = by_base[begin]
        record.duplicate = False
        key = _key(record, producer(record, schedule, target), end - begin) if enabled else None
        match = next((offset for previous, offset in representatives if key == previous), None) if enabled else None
        if match is not None:
            offsets[begin] = match
            record.duplicate = True
        else:
            offsets[begin] = size
            if enabled:
                representatives.append((key, size))
            size += end - begin
    return offsets, size
