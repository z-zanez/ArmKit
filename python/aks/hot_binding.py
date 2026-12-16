"""Reuse private, synchronously executed task descriptors for dense NumPy calls."""
import ctypes
from types import SimpleNamespace

import numpy as np

from .panel_binding import PanelBinding

MISS = object()


def _dense(a):
    return (type(a) is np.ndarray and a.size and a.flags.aligned
            and (a.flags.c_contiguous or a.flags.f_contiguous))


def _separate(arrays):
    ranges = sorted((a.ctypes.data, a.nbytes) for a in arrays)
    return all(start + length <= next_start
               for (start, length), (next_start, _) in zip(ranges, ranges[1:]))


def _grid_binding(call, roots):
    from .grid_launch import _GridBinding, _NativeGraphSequence
    from .pool import _Task
    batch = call.native_call.batch
    sequence = getattr(batch, '_sequence', None)
    if sequence is None:
        graph = getattr(batch, '_graph', None)
        if graph is None or not hasattr(batch.pool._handle, 'aks_pool_run_graph_sequence_bound'):
            return None
        sequence = _NativeGraphSequence(batch.pool, (graph,))
    elif batch._compiled._shared.domain is not None:
        return None
    groups = [[] for a in roots]
    ranges = [(a.ctypes.data, a.nbytes) for a in roots]
    bindings = (_GridBinding * len(sequence._graphs))()
    for index, graph in enumerate(sequence._graphs):
        stages = graph.stages
        tasks = (_Task * len(stages))(*(s.task for s in stages))
        bindings[index] = _GridBinding(tasks, len(tasks))
        for stage in stages:
            for table, count in ((stage.task.inputs, stage.input_count),
                                 (stage.task.outputs, stage.output_count)):
                for slot in range(count):
                    address = table[slot]
                    if address is not None:
                        for group, (start, size) in zip(groups, ranges):
                            if start <= address < start + size:
                                group.append((table, slot, address - start))
                                break
    if not all(groups):
        return None
    pool = batch.pool
    def dispatch(policy, result):
        return pool._handle.aks_pool_run_graph_sequence_bound(pool._pointer, sequence._pointer,
            bindings, len(bindings), ctypes.byref(result))
    # This private launch rebinds the graph on every call. Its fixed-address
    # entry cannot observe those bindings; the metadata guard remains valid.
    batch._native_replay = batch._native_dispatch = None
    batch._dispatch_kind = 'ctypes'
    batch._dispatch = dispatch
    return PanelBinding(groups, [start for start, _ in ranges])


def replay(owner, compiled, arrays, schema, output, *, grid=False):
    values = tuple(arrays.values())
    if not values or not all(map(_dense, values)) or (output is not None and not _dense(output)):
        return MISS
    if not _separate(values):
        return MISS
    core = compiled.core if grid else compiled
    token = grid and core.output_schema == ('none', ())
    if token and output is not None:
        return MISS
    if not grid and core.schedule is None:
        return MISS
    key = (core, compiled.grid if grid else None,
           id(compiled._shared) if grid else None, tuple(a.strides for a in values))
    cache = owner._hot_grid_call if grid else owner._hot_call
    if cache is None or cache.key != key:
        from .access import input_accesses
        access = input_accesses(core.kernel)
        if not grid and any(r.reference for r in access):
            return MISS
        writable = {r.name for r in access if r.write}
        # The cached launch owns its template allocations. Never pin user arrays.
        templates = {name: np.empty_like(a) for name, a in arrays.items()}
        if any(a.strides != templates[name].strides for name,a in arrays.items()):
            return MISS
        call = (compiled._prepare_bound(templates, schema) if grid else
                compiled._prepare_bound(templates, schema, retained=True))
        new = None
        try:
            outputs = call.native_call.outputs
            if len(outputs) != 1 or not _dense(outputs[0]):
                return MISS
            template = outputs[0]
            roots = (*templates.values(), template)
            binding = (_grid_binding(call, roots) if grid else
                       PanelBinding.from_call(call, templates.values(), template))
            if binding is None:
                return MISS
            new = SimpleNamespace(key=key, close=call.close, call=call, binding=binding,
                                  template=template, writable=writable)
        finally:
            if new is None:
                call.close()
        if grid:
            owner._hot_grid_call = new
        else:
            owner._hot_call = new
        if cache is not None:
            cache.close()
        cache = new
    if any(not arrays[name].flags.writeable for name in cache.writable if name in arrays):
        return MISS
    result = np.empty_like(cache.template) if output is None else output
    if output is not None and (not output.flags.writeable or output.shape != cache.template.shape
            or output.strides != cache.template.strides or output.dtype != cache.template.dtype
            or not _separate((*values, output))):
        return MISS
    cache.binding.replay(values, result, cache.call)
    return None if token else result
