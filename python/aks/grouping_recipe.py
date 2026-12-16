"""Replay a proven grid transformation on the currently traced source graph."""
from dataclasses import asdict
import hashlib
import json

from .resources import current_resources


def key_for(compiler, kernel, grid, target, backend, workers, cache_bytes, policy,
            budget, storage, shared):
    from .runtime import Compiler
    if type(compiler) is not Compiler:
        return None
    resources = current_resources()
    # Host affinity and private-cache discovery may vary between calls.
    if resources is None:
        return None
    context = (
        resources.to_dict(), tuple(p.digest for p in resources.performance_profiles))
    try:
        data = (hashlib.sha256(kernel.to_json().encode()).hexdigest(), grid, target.to_dict(),
                backend, workers, cache_bytes, context, None if policy is None else policy.to_dict(),
                None if budget is None else asdict(budget), None if storage is None else asdict(storage),
                shared, compiler.identity, compiler.toolchain.compiler, compiler.toolchain.flags)
        return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError):
        return None


def rebuild(kernel, grid, recipe):
    from .grid_grouping import ProgramGrouping, group_programs
    from .grid_rows import aggregate
    width, columns, resident, digest = recipe
    if width == 1:
        graph, physical = kernel, grid
    else:
        transform = aggregate if columns else group_programs
        try:
            grouped = transform(kernel, grid, width)
        except (ValueError, NotImplementedError):
            return None
        if grouped is None:
            return None
        graph, physical, _ = grouped
    if graph.digest != digest:
        return None
    return ProgramGrouping(graph, physical, columns, resident)
