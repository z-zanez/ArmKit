"""Choose consumer layouts for reads without moving their effect position."""
from dataclasses import dataclass, replace
import math


@dataclass(frozen=True)
class PackedRead:
    matrix: object
    axis: int
    value: object
    operands: tuple
    captures: tuple = ()


def _eager_token(token):
    pending, seen = [token], set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op in {'constant', 'memory_anchor', 'assertion', 'memory_token'}:
            continue
        if node.op != 'after':
            return False
        pending.extend(node.args)
    return True


def _packed_conversion(node, value):
    return (node.op == 'cast' and value.dtype.value == 'f32'
            and node.dtype.value in {'f16', 'bf16', 'i8'})


def read_layouts(nodes, outputs=(), *, dtypes=frozenset({'i8', 'f16', 'bf16'}), region_for=None,
                 floating_captures=False, converted=False):
    """Require every data use to consume the same complete packed view."""
    nodes, roots = tuple(nodes), set(outputs)
    users = {n: [] for n in nodes}
    for node in nodes:
        for axis, argument in enumerate(node.args):
            if argument in users:
                users[argument].append((node, axis))
    result = {}
    for read in nodes:
        if (read.op != 'memory_read'
                or (read.dtype.value not in dtypes and not (converted and read.dtype.value == 'f32'))
                or not read.shape or not math.prod(read.shape)):
            continue
        views, pending, consumers, valid = {read: (read, ())}, [read], [], True
        while pending and valid:
            value = pending.pop()
            if value in roots or not users[value]:
                valid = False
                break
            expression, signature = views[value]
            for user, axis in users[value]:
                if user.op == 'memory_token':
                    continue
                if user.op == 'after' and axis == 1 and _eager_token(user.args[0]):
                    mapped = expression, signature
                elif user.op in {'reshape', 'transpose'}:
                    if user.op == 'reshape' and (tuple(s for s in user.shape if s != 1)
                                                != tuple(s for s in value.shape if s != 1)):
                        valid = False
                        break
                    mapped = replace(user, args=(expression,)), (*signature, (user.op, user.attrs))
                elif converted and _packed_conversion(user, value):
                    mapped = replace(user, args=(expression,)), (*signature, ('cast', user.dtype.value, user.attrs))
                elif ((user.op == 'matmul' or
                       (user.op == 'batched_matmul' and axis == 1 and len(value.shape) == 2))
                      and math.prod(user.shape)
                      and user.args[0].dtype == value.dtype and value.dtype.value in dtypes):
                    consumers.append((user, axis, value, expression, signature))
                    continue
                else:
                    valid = False
                    break
                if user not in views:
                    views[user] = mapped
                    pending.append(user)
        if not valid or not consumers:
            continue
        matrix, axis, operand, value, signature = consumers[0]
        if all(other_axis == axis and other_signature == signature
               for _, other_axis, _, _, other_signature in consumers):
            result[read] = PackedRead(matrix, axis, value,
                                     tuple(dict.fromkeys(c[2] for c in consumers)))
    from .cross_packed import read_captures
    result.update(read_captures(nodes, outputs, dtypes=dtypes, existing=result, region_for=region_for,
                                floating=floating_captures, converted=converted))
    return result
