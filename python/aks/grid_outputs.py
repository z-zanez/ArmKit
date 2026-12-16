"""Canonical result aliases shared by composed launch and tuning allocation."""
import numpy as np


def output_aliases(kernel, composed):
    keys = kernel.outputs if composed else tuple(range(len(kernel.outputs)))
    first = {}
    return tuple(first.setdefault(key, i) for i, key in enumerate(keys))


def result_contract(kernel, grid, returns, composed):
    aliases = output_aliases(kernel, composed)
    extra = dict(aliases=list(aliases)) if aliases != tuple(range(len(aliases))) else {}
    return dict(structure=returns, **extra, outputs=[] if returns == ('none', ()) else
                [dict(shape=list(grid+n.shape), dtype=n.dtype.value) for n in kernel.outputs])


def allocate_outputs(compiled):
    aliases = output_aliases(compiled.kernel, compiled.core.schedule is None)
    arrays = {}
    for index, node in zip(aliases, compiled.kernel.outputs):
        if index not in arrays:
            arrays[index] = np.empty(compiled.grid + node.shape, node.dtype.numpy_name)
    return tuple(arrays[index] for index in aliases)
