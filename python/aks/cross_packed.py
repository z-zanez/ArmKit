"""Propagate one immutable packed-read layout through for-loop captures."""
from dataclasses import replace
import math


def read_captures(nodes, outputs, *, dtypes, existing=(), region_for=None, floating=False, converted=False):
    from .control_flow import loop_key, loop_region
    from .packed_reads import PackedRead, _eager_token, _packed_conversion
    dtypes = set(dtypes) & ({'i8', 'f16', 'bf16', 'f32'} if floating else {'i8', 'f16', 'bf16'})
    if not dtypes:
        return {}
    region_for = region_for or loop_region

    def visit(seed, graph_nodes, roots, expression, signature, path, tokens=()):
        def eager(token):
            if token in tokens or _eager_token(token):
                return True
            return token.op == 'after' and all(eager(a) for a in token.args)
        users = {n: [] for n in graph_nodes}
        for node in graph_nodes:
            for axis, argument in enumerate(node.args):
                if argument in users:
                    users[argument].append((node, axis))
        pending = [(seed, expression, signature)]
        seen, consumers = set(), []
        while pending:
            value, mapped, view = pending.pop()
            if value in seen:
                continue
            seen.add(value)
            if value in roots or not users.get(value):
                return None
            for user, axis in users[value]:
                if user.op == 'memory_token':
                    continue
                if user.op == 'after' and axis == 1 and eager(user.args[0]):
                    pending.append((user, mapped, view))
                elif user.op in {'reshape', 'transpose'}:
                    if user.op == 'reshape' and (tuple(s for s in user.shape if s != 1)
                                                 != tuple(s for s in value.shape if s != 1)):
                        return None
                    pending.append((user, replace(user, args=(mapped,)),
                                    (*view, (user.op, user.attrs))))
                elif converted and _packed_conversion(user, value):
                    pending.append((user, replace(user, args=(mapped,)),
                                    (*view, ('cast', user.dtype.value, user.attrs))))
                elif user.op == 'loop_result' and axis > user.attr('state_count'):
                    if math.prod(value.shape) <= 1:
                        return None
                    name = f'capture_{axis - user.attr("state_count") - 1}'
                    region = region_for(user)
                    parameter = next((p for p in region.inputs if p.attr('name') == name), None)
                    if parameter is None:
                        return None
                    found = visit(parameter, region.nodes, region.outputs, mapped, view,
                                  (*path, (loop_key(user), name)),
                                  frozenset(p for p in region.inputs if not p.shape
                                            and p.dtype.value == 'i32'))
                    if found is None:
                        return None
                    consumers.extend(found)
                elif ((user.op == 'matmul' or (user.op == 'batched_matmul' and axis == 1
                                               and len(value.shape) == 2))
                      and math.prod(user.shape) and user.args[0].dtype == value.dtype
                      and value.dtype.value in dtypes):
                    consumers.append((user, axis, value, mapped, view, path))
                else:
                    return None
        return consumers

    result = {}
    for read in nodes:
        if (read in existing or read.op != 'memory_read'
                or (read.dtype.value not in dtypes and not (converted and read.dtype.value == 'f32'))
                or not read.shape or not math.prod(read.shape)):
            continue
        consumers = visit(read, nodes, outputs, read, (), ())
        if not consumers or not any(c[5] for c in consumers):
            continue
        matrix, axis, _, value, signature, _ = consumers[0]
        if any(c[1] != axis or c[4] != signature for c in consumers):
            continue
        operands = tuple(dict.fromkeys(c[2] for c in consumers if not c[5]))
        captures = tuple(dict.fromkeys((c[5], c[2]) for c in consumers if c[5]))
        result[read] = PackedRead(matrix, axis, value, operands, captures)
    return result
