"""Pure expression identity over physical views, without reading tensor data."""
from dataclasses import dataclass

from .access_analysis import AccessAnalysis
from .ir import Kernel, Tensor, input_tensor
from .partition import POINTWISE
from .preparation_views import operand_view


@dataclass(frozen=True)
class BoundExpression:
    kernel: object
    views: tuple


def bind_expression(node, program, inputs, *, storage=None, node_limit=256):
    """Replace maximal input views by canonical leaves; retain typed operations.

    Equal contents are not a proof. The caller still owns numerical-mode,
    format, effect-order, writer-epoch and lifetime compatibility.
    """
    # Bound even view-only chains before invoking the recursive view resolver.
    seen, work = set(), [node]
    while work:
        value = work.pop()
        if value in seen:
            continue
        seen.add(value)
        if len(seen) > node_limit:
            return None
        work.extend(value.args)
    access, mapped, leaves, keys = AccessAnalysis(), {}, {}, {}
    pending, visited = [(node, False)], set()
    allowed = (POINTWISE - {'after'}) | {'constant', 'arange', 'transpose', 'index'}
    while pending:
        value, ready = pending.pop()
        if value in mapped:
            continue
        if value not in visited:
            visited.add(value)
            if len(visited) > node_limit or any(type(dim) is not int for dim in value.shape):
                return None
        view = access.view(value)
        if view is not None:
            key = operand_view(value, program, inputs, storage=storage)
            if key not in leaves:
                name = 'operand_'+str(len(leaves))
                leaves[key] = input_tensor(name, value.shape, value.dtype)
                keys[name] = key
            mapped[value] = leaves[key]
            continue
        if value.op not in allowed:
            return None
        if not ready:
            pending.append((value, True))
            pending.extend((arg, False) for arg in reversed(value.args))
            continue
        mapped[value] = Tensor(value.op, value.type, tuple(mapped[arg] for arg in value.args),
                               value.attrs, source=value.source)
    from .transforms import _common_subexpressions
    kernel = _common_subexpressions(Kernel('operand', mapped[node]))
    return BoundExpression(kernel, tuple(keys[leaf.attr('name')] for leaf in kernel.inputs))
