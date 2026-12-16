"""Coordinate private matrix planes with complete matrix consumers."""
from dataclasses import replace

from .control_flow import regions, _canonical_region
from .ir import Kernel, Tensor
from .partition import POINTWISE
from .types import TensorType


_REDUCTIONS = {'sum', 'max', 'min'}
_REGIONS = {'loop_result', 'while_result', 'conditional_result'}


def _transpose(value):
    if not value.shape:
        return value
    if len(value.shape) == 1:
        return value.reshape(value.shape[0], 1)
    if value.op == 'transpose' and value.attr('axes') == (1, 0):
        return value.args[0]
    return value.T


def _closed_half_boundaries(plane, users, outputs):
    if plane & outputs:
        return False
    found = False
    pending, seen = [], set()
    for value in plane:
        for user in users[value] - plane:
            if user.op in _REDUCTIONS and user.attr('axis') == 1:
                continue
            if value.dtype.value not in {'bf16', 'f16', 'f32'}:
                return False
            pending.append((value, user, False))
    while pending:
        value, user, transposed = pending.pop()
        if (value, user, transposed) in seen:
            continue
        seen.add((value, user, transposed))
        if user.op == 'matmul' and (user.args[0] is value) != (user.args[1] is value):
            if transposed != (user.args[1] is value):
                return False
            found = True
            continue
        if user in outputs or not users[user]:
            return False
        if user.op == 'transpose' and user.attr('axes') == (1, 0):
            transposed = not transposed
        elif user.op != 'after' or user.args[1] is not value:
            return False
        pending.extend((user, following, transposed) for following in users[user])
    return found


def orient_reduction_planes(kernel):
    """Keep interfaces fixed while making independent reduction outputs contiguous.

    Only closed planes feeding compatible matrix consumers are considered.
    Lowering must still prove that fused consumer storage actually occurs.
    """
    mapping, changed, region_cache = {}, False, {}
    for node in kernel.nodes:
        attrs, source = dict(node.attrs), node.source
        if node.op in _REGIONS:
            nested = []
            for field, child in regions(node):
                key = node.attr(field)
                if key not in region_cache:
                    region_cache[key] = orient_reduction_planes(child)
                result = region_cache[key]
                if result.to_json() != child.to_json():
                    attrs[field] = _canonical_region(result, key)
                nested.append((field, result))
            source = source.with_regions(nested)
        args = tuple(mapping[a] for a in node.args)
        mapping[node] = (node if args == node.args and attrs == dict(node.attrs) and source == node.source
                         else replace(node, args=args, attrs=tuple(attrs.items()), source=source))
        changed |= mapping[node] is not node
    if changed:
        kernel = Kernel(kernel.name, tuple(mapping[n] for n in kernel.outputs), locations=kernel.locations)
    users = {n: set() for n in kernel.nodes}
    for node in kernel.nodes:
        for arg in node.args:
            users[arg].add(node)
    selected, roots = set(), set()
    outputs = set(kernel.outputs)
    for root in kernel.nodes:
        if (root.op != 'matmul' or root in outputs or len(root.shape) != 2
                or root.args[0].dtype.value not in {'bf16', 'f16', 'f32'}
                or not all(type(d) is int and d > 1 for d in root.shape)):
            continue
        plane, pending, axes = {root}, [root], set()
        while pending:
            producer = pending.pop()
            for user in users[producer]:
                if user.op in _REDUCTIONS:
                    axes.add(user.attr('axis'))
                elif (user.op in POINTWISE and user.shape == root.shape and user not in plane
                      and (user.op != 'after' or user.args[1] is producer)):
                    plane.add(user)
                    pending.append(user)
        if (axes != {1} or plane & selected
                or not _closed_half_boundaries(plane, users, outputs)):
            continue
        roots.add(root)
        selected.update(plane)
    if not roots:
        return kernel
    mapping, physical = {}, {}
    for node in kernel.nodes:
        args = tuple(mapping[a] for a in node.args)
        if node in roots:
            physical[node] = replace(_transpose(args[1]) @ _transpose(args[0]), source=node.source)
            mapping[node] = _transpose(physical[node])
        elif node in selected:
            oriented_args = tuple(physical[a] if a in physical else _transpose(mapping[a]) for a in node.args)
            shape, attrs = tuple(reversed(node.shape)), dict(node.attrs)
            if node.op == 'broadcast_to':
                attrs['shape'] = shape
            physical[node] = Tensor(node.op, TensorType(shape, node.dtype), oriented_args,
                                    tuple(attrs.items()), source=node.source)
            mapping[node] = _transpose(physical[node])
        elif node.op in _REDUCTIONS and node.args[0] in physical:
            attrs = dict(node.attrs)
            attrs['axis'] = 1 - attrs['axis']
            shape = tuple(reversed(node.shape)) if attrs['keepdims'] else node.shape
            reduced = Tensor(node.op, TensorType(shape, node.dtype), (physical[node.args[0]],),
                             tuple(attrs.items()), source=node.source)
            mapping[node] = _transpose(reduced) if attrs['keepdims'] else reduced
        else:
            mapping[node] = node if args == node.args else replace(node, args=args)
    return Kernel(kernel.name, tuple(mapping[n] for n in kernel.outputs), locations=kernel.locations)


def has_direct_packing(program):
    def found(block):
        return any(ins.attrs.get('consumer_packed_reduction') or
                   ins.attrs.get('consumer_column_snapshot') or found(ins.body) for ins in block)
    return found(program.body)
