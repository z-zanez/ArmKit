"""Propagate static affine demands through private pure expression regions."""
from dataclasses import dataclass, replace

from .indexing import index_map
from .ir import Tensor
from .partition import POINTWISE
from .types import TensorType


def _demand_shape(shape, coordinates):
    result = [1] * len(shape)
    for axis, _, _ in coordinates:
        if axis is not None:
            result[axis] = shape[axis]
    return tuple(result)


def _view(node, shape, coordinates):
    if node.op == 'constant':
        return node
    key, axes = [], []
    for extent, (axis, start, step) in zip(node.shape, coordinates):
        if axis is None:
            key.append(start)
            continue
        count = shape[axis]
        stop = start + count * step
        key.append(slice(None) if (start, step, count) == (0, 1, extent) else
                   slice(0, 0, 1) if count == 0 else
                   slice(start, None if step < 0 and stop < 0 else stop, step))
        axes.append(axis)
    identity = len(key) == len(axes) and all(item == slice(None) for item in key)
    value = node if identity else node[tuple(key)]
    order = tuple(sorted(range(len(axes)), key=axes.__getitem__))
    if order != tuple(range(len(axes))):
        value = value.transpose(*order)
    if len(axes) != len(shape):
        value = value[tuple(slice(None) if axis in axes else None for axis in range(len(shape)))]
    return value


def _reduction_demand(node, shape, coordinates):
    """Lift output coordinates without slicing or reordering the reduced axis."""
    parent, reduced = node.args[0], node.attr('axis')
    if any(type(dim) is not int for dim in parent.shape):
        return None
    used = tuple(sorted({a for a, _, _ in coordinates if a is not None}))
    if any(dim != 1 for i, dim in enumerate(shape) if i not in used):
        return None
    compact = tuple(shape[a] for a in used)
    axes = {a: i for i, a in enumerate(used)}
    compact_coordinates = tuple((None if a is None else axes[a], start, step)
                                for a, start, step in coordinates)
    # New singleton axes alone do not justify rematerializing a reduction.
    if (compact == node.shape and compact_coordinates ==
            tuple((i, 0, 1) for i in range(len(node.shape)))):
        return None
    post_axes = tuple(i if i in used else None for i in range(len(shape)))
    shape, coordinates = compact, compact_coordinates
    kept = node.attr('keepdims')
    mapped = coordinates[reduced][0] if kept else None
    if mapped is not None:
        # An empty slice of the kept singleton cannot stand for a reduction.
        if shape[mapped] != 1:
            return None
        child_shape = tuple(parent.shape[reduced] if i == mapped else dim
                            for i, dim in enumerate(shape))
        ordered = list(coordinates)
        ordered[reduced] = (mapped, 0, 1)
        axis, keepdims = mapped, True
    else:
        axis, keepdims = min(reduced, len(shape)), False
        child_shape = shape[:axis] + (parent.shape[reduced],) + shape[axis:]
        ordered = [(None if a is None else a + (a >= axis), start, step)
                   for i, (a, start, step) in enumerate(coordinates)
                   if not kept or i != reduced]
        ordered.insert(reduced, (axis, 0, 1))
    attrs = tuple((name, axis if name == 'axis' else keepdims if name == 'keepdims' else value)
                  for name, value in node.attrs)
    return (parent, child_shape, tuple(ordered)), attrs, post_axes


@dataclass(frozen=True)
class _DemandRegion:
    result: Tensor
    visited: frozenset
    private: frozenset
    demands: tuple
    retained: frozenset


def _analyze_region(root, users, outputs, access, *, reductions=False, shared=False):
    shape = root.shape
    if any(type(dim) is not int for dim in shape):
        return None
    initial = (root, shape, tuple((i, 0, 1) for i in range(len(shape))))
    states, children, transformed, retained, reduction_attrs, reduction_axes = {}, {}, {}, set(), {}, {}
    pending = [initial]
    while pending:
        state = pending.pop()
        if state in states:
            continue
        node, shape, coordinates = state
        if any(type(dim) is not int for dim in node.shape):
            return None
        identity = (shape == node.shape and
                    coordinates == tuple((i, 0, 1) for i in range(len(shape))))
        if ((identity and node is not root and node.op not in {'transpose', 'index'})
                or access.view(node) is not None or node.op == 'constant'):
            states[state] = 'leaf'
            retained.add(node)
            continue
        if node.op == 'transpose':
            ordered = [None] * len(coordinates)
            for axis, source_axis in enumerate(node.attr('axes')):
                ordered[source_axis] = coordinates[axis]
            args = ((node.args[0], shape, tuple(ordered)),)
            states[state] = 'view'
        elif node.op == 'index':
            parent = node.args[0]
            if any(type(dim) is not int for dim in parent.shape):
                return None
            ordered = []
            for axis, start, step in index_map(parent.shape, node.attr('index')):
                if axis is None:
                    ordered.append((None, start, 0))
                else:
                    output, origin, stride = coordinates[axis]
                    ordered.append((output, start + step * origin, step * stride))
            args = ((parent, shape, tuple(ordered)),)
            states[state] = 'view'
        elif reductions and node.op in {'sum', 'min', 'max', 'argmin', 'argmax'}:
            demand = _reduction_demand(node, shape, coordinates)
            if demand is None:
                return None
            signature = (shape, coordinates)
            if node in transformed and transformed[node] != signature:
                return None
            transformed[node] = signature
            child, reduction_attrs[state], reduction_axes[state] = demand
            args = (child,)
            states[state] = 'reduction'
        elif node.op in POINTWISE and node.op != 'after':
            signature = (shape, coordinates)
            if node in transformed and transformed[node] != signature:
                return None
            transformed[node] = signature
            args = []
            for arg in node.args:
                leading = len(node.shape) - len(arg.shape)
                ordered = tuple((None, 0, 0) if dim == 1 and node.shape[leading+i] != 1
                                else coordinates[leading+i] for i, dim in enumerate(arg.shape))
                args.append((arg, shape, ordered))
            args = tuple(args)
            states[state] = 'pointwise'
        else:
            return None
        children[state] = args
        pending.extend(reversed(args))

    if not transformed:
        return None
    visited = {node for node, _, _ in states}
    private = set(transformed) | {node for (node, _, _), kind in states.items()
                                  if kind == 'view' and node is not root}
    if any(node in outputs or (not shared and not users[node] <= visited) for node in private):
        return None
    reachable, pending = set(), list(retained)
    while pending:
        node = pending.pop()
        if node in reachable:
            continue
        if node in transformed:
            return None
        reachable.add(node)
        pending.extend(node.args)

    result, pending = {}, [(initial, False)]
    while pending:
        state, ready = pending.pop()
        if state in result:
            continue
        node, shape, coordinates = state
        if not ready and state in children:
            pending.append((state, True))
            pending.extend((arg, False) for arg in reversed(children[state]))
            continue
        if states[state] == 'leaf':
            value = _view(node, shape, coordinates)
        elif states[state] == 'view':
            value = result[children[state][0]]
            value = replace(value, source=value.source.merge(node.source))
        else:
            projected = _demand_shape(shape, coordinates)
            args = tuple(result[arg] for arg in children[state])
            attrs = (reduction_attrs[state] if states[state] == 'reduction' else
                     (('shape', projected),) if node.op == 'broadcast_to' else node.attrs)
            if states[state] == 'reduction':
                axes = reduction_axes[state]
                reduced_shape = tuple(dim for dim, axis in zip(projected, axes) if axis is not None)
                value = Tensor(node.op, TensorType(reduced_shape, node.dtype), args, attrs, source=node.source)
                if None in axes:
                    value = value[tuple(None if axis is None else slice(None) for axis in axes)]
                    value = replace(value, source=node.source)
            else:
                value = Tensor(node.op, TensorType(projected, node.dtype), args, attrs, source=node.source)
        result[state] = value
    demands = tuple((node, (_demand_shape(shape, coordinates), coordinates))
                    for node, (shape, coordinates) in transformed.items())
    return _DemandRegion(result[initial], frozenset(visited), frozenset(private), demands, frozenset(reachable))


def _region(root, users, outputs, access, *, reductions=False):
    region = _analyze_region(root, users, outputs, access, reductions=reductions)
    return None if region is None else (region.result, region.visited)


def propagate_slices(kernel):
    from .layout_transforms import _propagate_regions
    return _propagate_regions(kernel, 'index', _region)


def propagate_storage_casts(kernel):
    """Widen input elements at their view consumers instead of in a full array."""
    from .access_analysis import AccessAnalysis
    from .layout_transforms import _rewrite_regions
    widening = {('f16', 'f32'), ('bf16', 'f32'), ('i8', 'i32'), ('u8', 'i32')}
    users = {node: set() for node in kernel.nodes}
    for node in kernel.nodes:
        for arg in node.args:
            users[arg].add(node)
    access, casts, replacements = AccessAnalysis(), {}, {}
    for node in kernel.nodes:
        if (node.op == 'cast' and node not in kernel.outputs and users[node]
                and (node.args[0].dtype.value, node.dtype.value) in widening
                and access.view(node.args[0]) is not None
                and all(user.op in {'index', 'transpose'} for user in users[node])
                and all(type(size) is int for size in node.shape)):
            casts[node] = node.args[0], node
        elif node.op in {'index', 'transpose'} and node.args[0] in casts:
            source, conversion = casts[node.args[0]]
            view = Tensor(node.op, TensorType(node.shape, source.dtype), (source,),
                          node.attrs, source=node.source)
            replacements[node] = Tensor('cast', node.type, (view,), conversion.attrs,
                                        source=node.source.merge(conversion.source))
            casts[node] = view, conversion
    return _rewrite_regions(kernel, replacements) if replacements else kernel
