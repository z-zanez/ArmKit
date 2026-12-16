"""Conservative, data-independent ownership proofs for source task grids."""

from collections import OrderedDict
from dataclasses import dataclass, replace
from itertools import chain
import math
import os
import threading
from types import SimpleNamespace
import weakref

import numpy as np

from .control_flow import regions
from .ir import Kernel, Tensor, input_tensor
from .reference_views import VIEW_OPS, InterpretedReferenceView
from .source_memory import MEMORY_OPS
from .grid_intervals import Bounds, Offsets, bounds, singleton, evaluate, map_view


_PURE = frozenset(('constant', 'arange', 'add', 'sub', 'mul', 'lt', 'le', 'gt', 'ge',
    'eq', 'ne', 'logical_and', 'logical_or', 'logical_xor', 'logical_not', 'bit_and',
    'bit_or', 'bit_xor', 'bit_not', 'shift_left', 'shift_right', 'floor_div', 'modulo',
    'reshape', 'transpose', 'broadcast_to', 'index', 'select', 'cast', 'after'))


@dataclass(frozen=True)
class _Reference:
    name: str
    shape: tuple
    views: tuple = ()

    def offset(self, index):
        for node in reversed(self.views):
            source = SimpleNamespace(shape=node.args[0].shape, dtype=np.dtype(node.dtype.numpy_name))
            index = InterpretedReferenceView(source, node).offset(index)
        return index

    def interval(self, value):
        for node in reversed(self.views): value = map_view(value, node)
        return value


class _Budget:
    def __init__(self, limit): self.remaining = limit

    def spend(self, count):
        self.remaining -= max(1, count)
        if self.remaining < 0:
            raise ValueError('grid ownership proof exceeds its resource budget; use smaller launch tiles or grids')


def _merge(left, right):
    return None if left is None or right is None else left | right


def reference_footprints(kernel, coordinates, budget, *, compact=True, analysis=None):
    """Return root -> (read/write interval unions); None means the whole root.

    Only coordinates and constant integer expressions are evaluated. Caller
    array contents are never sampled, so the proof remains valid on replay.
    """
    footprints = {}

    def visit(graph, bindings, collect=True):
        values, region_results = {}, {}
        for node in graph.nodes:
            budget.spend(1)
            args = [values[a] for a in node.args]
            value = None
            if node.op in ('input', 'buffer_input'):
                value = bindings.get(node.attr('name'))
            elif node.op in VIEW_OPS:
                root = args[0]
                value = _Reference(root.name, node.shape, root.views + (node,))
            elif node.op in MEMORY_OPS:
                if collect and node.op in ('memory_read', 'memory_write'):
                    if analysis is not None:
                        analysis.record(node, args, values)
                        values[node] = value
                        continue
                    root, indices = args[1:3]
                    mask = args[-2] if dict(node.attrs).get('masked') else np.asarray(True)
                    offsets = None
                    if not math.prod(node.args[2].shape) or singleton(mask) == 0:
                        offsets = Offsets()
                    elif isinstance(indices, Bounds):
                        low, high = max(0, indices.low), min(math.prod(root.shape)-1, indices.high)
                        if low <= high:
                            mapped = root.interval(Bounds(low, high))
                            offsets = Offsets(((mapped.low, mapped.high),))
                        else: offsets = Offsets()
                    elif indices is not None:
                        if isinstance(mask, Bounds): mask = None
                        budget.spend(math.prod(np.broadcast_shapes(indices.shape, mask.shape))
                                     if mask is not None else indices.size)
                        if mask is None: selected = indices
                        else:
                            indexed, active = np.broadcast_arrays(indices, mask)
                            selected = indexed[active]
                        offsets = Offsets.points(root.offset(int(i)) for i in np.asarray(selected).flat
                                                if 0 <= int(i) < math.prod(root.shape))
                    read, write = footprints.get(root.name, (Offsets(), Offsets()))
                    if node.op == 'memory_read': read = _merge(read, offsets)
                    else: write = _merge(write, offsets)
                    footprints[root.name] = read, write
            elif regions(node):
                key = (node.op, node.args, tuple((k, v) for k, v in node.attrs if k != 'output_index'))
                if key not in region_results:
                    children = tuple(child for _, child in regions(node))
                    if node.op == 'conditional_result':
                        captured = {f'capture_{i}': a for i, a in enumerate(args[1:])}
                        predicate = singleton(args[0])
                        if predicate is not None:
                            result = visit(children[0 if predicate else 1], captured, collect)
                        else:
                            alternatives = [visit(child, captured, collect) for child in children]
                            if compact:
                                from .grid_while import _join
                                join = _join if analysis is None else analysis.join
                                result = tuple(join(a, b) for a, b in zip(*alternatives))
                            else:
                                result = (None,) * len(children[0].outputs)
                    else:
                        count = node.attr('state_count')
                        start = count + (node.op == 'loop_result')
                        captured = {f'capture_{i}': a for i, a in enumerate(args[start:])}
                        trip_count = singleton(args[0]) if node.op == 'loop_result' else None
                        if compact and node.op == 'while_result':
                            from .grid_while import while_invariant
                            header, entered, result = while_invariant(
                                children[0], children[1], args[:count], captured,
                                tuple(arg.dtype for arg in node.args[:count]),
                                lambda graph, env: visit(graph, env, False))
                            # Condition effects occur even on the final false test.
                            visit(children[0], header, collect)
                            if entered is not None: visit(children[1], entered, collect)
                        elif trip_count is not None and (not compact or max(0, trip_count) <= 64):
                            iterations = max(0, trip_count)
                            budget.spend(iterations)
                            result = tuple(args[1:start])
                            for iteration in range(iterations):
                                local = dict(captured, iteration=np.asarray(iteration, dtype='i4'))
                                local.update((f'state_{i}', a) for i, a in enumerate(result))
                                result = visit(children[0], local, collect)
                        else:
                            # Analyze all iterations together. Only unchanged state
                            # is retained; other state can vary across the full dtype.
                            trips = bounds(args[0], node.args[0].dtype) if node.op == 'loop_result' else None
                            high = max(0, trips.high-1) if trips is not None else 2147483646
                            local = dict(captured, iteration=Bounds(0, high) if compact and node.op == 'loop_result' else None)
                            local.update((f'state_{i}', None) for i in range(count))
                            body = children[-1]
                            initial = args[1:start] if node.op == 'loop_result' else args[:count]
                            for i, output in enumerate(body.outputs):
                                if output.op == 'input' and output.attr('name') == f'state_{i}':
                                    local[f'state_{i}'] = initial[i]
                            for child in children: visit(child, local, collect)
                            result = (None,) * count
                    region_results[key] = result
                value = region_results[key][node.attr('output_index')]
            elif node.op == 'axis_extent':
                extent = node.args[0].shape[node.attr('axis')]
                if type(extent) is int:
                    value = np.asarray(extent, dtype='i4')
            elif node.op == 'after':
                value = args[1]
            elif analysis is not None and node.op in _PURE and node.dtype.value in ('bool', 'i32', 'i8', 'u8'):
                value = analysis.evaluate(node, args)
            elif (compact and node.op in _PURE and node.dtype.value in ('bool', 'i32', 'i8', 'u8')
                  and (any(a is None or isinstance(a, Bounds) for a in args) or math.prod(node.shape) > 256)):
                value = evaluate(node, args)
            elif (node.op in _PURE and node.dtype.value in ('bool', 'i32', 'i8', 'u8')
                  and all(a is not None and not isinstance(a, _Reference) for a in args)):
                budget.spend(math.prod(node.shape))
                # Reuse the independent IR interpreter for exact integer wrapping,
                # division, masking and view semantics instead of a second algebra.
                parameters = tuple(input_tensor(f'address_{i}', a.shape, n.dtype)
                                   for i, (n, a) in enumerate(zip(node.args, args)))
                expression = replace(node, args=parameters)
                inputs = {f'address_{i}': a for i, a in enumerate(args)}
                value = Kernel('grid_address', expression).interpret(**inputs)[0]
            values[node] = value
        return tuple(values[node] for node in graph.outputs)

    bindings = {n.attr('name'): _Reference(n.attr('name'), n.shape)
                for n in kernel.inputs if n.op == 'buffer_input'}
    bindings.update(coordinates)
    visit(kernel, bindings)
    return footprints


class _OwnershipOverlap(ValueError): pass


def _prove(kernel, coordinates, limit, *, compact):
    budget, previous = _Budget(limit), {}

    def overlap(a, b):
        if (a is not None and not a) or (b is not None and not b): return False
        return a is None or b is None or not a.isdisjoint(b)

    for program, ids in enumerate(coordinates):
        budget.spend(1)
        current = reference_footprints(kernel, ids, budget, compact=compact)
        for name, (read, write) in current.items():
            old_read, old_write = previous.get(name, (Offsets(), Offsets()))
            budget.spend(sum(len(a.intervals) for a in (read, write, old_read, old_write) if a is not None))
            if overlap(write, old_read) or overlap(write, old_write) or overlap(read, old_write):
                raise _OwnershipOverlap(f'grid ordinary accesses to {name} may overlap across programs '
                                        f'(program {program}); use disjoint indices or atomic operations')
            previous[name] = _merge(old_read, read), _merge(old_write, write)


def prove_grid_ownership(kernel, coordinates, *, limit=2_000_000):
    """Reject ordinary cross-program RAW/WAR/WAW hazards before any task runs."""
    from .source_memory import reference_modes
    if 'plain' not in reference_modes(kernel).values(): return
    iterator, consumed = iter(coordinates), []
    def record():
        for ids in iterator:
            consumed.append(ids)
            yield ids
    try:
        _prove(kernel, record(), limit, compact=True)
    except _OwnershipOverlap:
        # Envelopes may overlap for disjoint interleaved lanes. Retain the
        # existing bounded exact proof, including when coordinates is a generator.
        _prove(kernel, chain(consumed, iterator), limit, compact=False)


_SHAPE_PROOFS = threading.local()
_SHAPE_PROOF_LIMIT = 64


def _shape_proof_cache():
    pid = os.getpid()
    if getattr(_SHAPE_PROOFS, 'pid', None) != pid:
        _SHAPE_PROOFS.pid, _SHAPE_PROOFS.entries = pid, OrderedDict()
    return _SHAPE_PROOFS.entries


def prove_grid_shape(kernel, grid, *, limit=2_000_000):
    """Prove a rectangular launch symbolically, retaining exact bounded fallback."""
    from .grid_context import validate_grid
    grid = validate_grid(grid)
    # Native Kernel/Tensor nodes are immutable. Custom graph implementations
    # retain their original inspection behavior rather than sharing a proof.
    cache = (_shape_proof_cache() if type(kernel) is Kernel and type(limit) is int
             and all(type(node) is Tensor for node in kernel.nodes) else None)
    if cache is not None:
        key = weakref.ref(kernel), grid, limit
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    result = _prove_grid_shape(kernel, grid, limit=limit)
    if cache is not None:
        cache[key] = result
        while len(cache) > _SHAPE_PROOF_LIMIT:
            cache.popitem(last=False)
    return result


def _prove_grid_shape(kernel, grid, *, limit):
    from .grid_affine import GridAffineAnalysis
    from .source_memory import reference_modes
    if not math.prod(grid): return 'empty'
    if 'plain' not in reference_modes(kernel).values(): return 'independent'
    analysis, budget = GridAffineAnalysis(grid), _Budget(limit)
    ids = {f'_aks_grid_id_{axis}': analysis.coordinate(axis) for axis in range(len(grid))}
    reference_footprints(kernel, ids, budget, analysis=analysis)
    if analysis.proves_ownership(budget): return 'symbolic'
    coordinates = ({f'_aks_grid_id_{axis}': np.asarray(index, dtype='i4')
                    for axis, index in enumerate(position)} for position in np.ndindex(grid))
    prove_grid_ownership(kernel, coordinates, limit=limit)
    return 'enumerated'


def validate_grid_calls(calls):
    """Keep input roots identical and outputs/scratch private after source proof."""
    from .runtime import PreparedCall
    from .shared_memory import _root_key
    if any(not isinstance(call, PreparedCall) for call in calls):
        raise TypeError('grid programs require native prepared single-kernel calls')
    common, private, tensors = None, [], {}
    digest = calls[0].executable.kernel.digest if calls else None
    for call in calls:
        if call.executable.kernel.digest != digest:
            raise ValueError('grid tasks must execute the same compiled program')
        ordinary = {}
        for node, a in zip(call.executable.kernel.inputs, call.inputs):
            name = node.attr('name')
            if name.startswith('_aks_grid_id_'):
                private.append((a, False))
            else:
                ordinary[name] = _root_key(a)
                tensors[ordinary[name]] = a
        if common is not None and common != ordinary:
            raise ValueError('grid tasks require identical ordinary input roots')
        common = ordinary
        private.extend((a, True) for a in (*call.outputs, call.workspace))
    intervals = []
    for a, write in private:
        if not a.flags.c_contiguous: raise ValueError('grid private buffers must be contiguous')
        if write and any(np.shares_memory(a, b) for b in tensors.values()):
            raise ValueError('grid outputs/workspaces must not overlap inputs')
        if a.nbytes: intervals.append((a.ctypes.data, a.ctypes.data + a.nbytes))
    high = -1
    for start, stop in sorted(intervals):
        if start < high: raise ValueError('grid outputs/workspaces and coordinates must be private')
        high = stop
