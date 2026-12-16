"""Reuse unchanged checked read snapshots within one materialization region."""
from functools import wraps
import math

_PURE = frozenset({"constant", "input", "arange", "axis_extent", "axis_indices",
    "reshape", "transpose", "index", "broadcast_to", "add", "sub", "mul",
    "lt", "le", "gt", "ge", "eq", "ne", "select", "logical_and", "logical_or",
    "logical_xor", "logical_not"})


def scoped(function):
    @wraps(function)
    def call(driver, nodes, **kwargs):
        prior = getattr(driver, "_read_snapshots", None)
        excluded = getattr(driver, "_read_snapshot_excluded", ())
        # Nested control may mutate references or rebind scalar state. Never
        # carry a parent's read fact across entering or leaving such a region.
        if prior is not None:
            prior.clear()
        driver._read_snapshots = {}
        driver._read_snapshot_excluded = frozenset(kwargs.get("once", ()))
        try:
            return function(driver, nodes, **kwargs)
        finally:
            driver._read_snapshots = prior
            driver._read_snapshot_excluded = excluded
            if prior is not None:
                prior.clear()
    return call


def _root(driver, reference):
    from .reference_views import reference_path
    root, _ = reference_path(reference, driver.reference_sources)
    return driver.buffer_refs.get(root)


def _signature(driver, read):
    if (read.dtype.value not in {"f32", "i32"} or not read.shape
            or not math.prod(read.shape) or not dict(read.attrs).get("masked")
            or read in driver._read_snapshot_excluded
            or read in getattr(driver, "fp32_panel_choices", {})
            or read in getattr(driver, "read_layouts", {})):
        return None
    memo = {}
    def visit(value):
        if value in memo:
            return memo[value]
        if len(memo) >= 256:
            return None
        memo[value] = None
        if value.op == "after":
            result = (visit(value.args[1])
                      if driver.completed_capture_effect(value.args[0]) else None)
        elif value.op in _PURE:
            # Metadata never reads the reference itself. Inputs are stable
            # values within this region; public Buffer aliasing is prohibited.
            if value.op in {"input", "axis_extent", "axis_indices"}:
                result = value
            else:
                args = tuple(visit(a) for a in value.args)
                result = ((value.op, value.type, value.attrs, args)
                          if all(a is not None for a in args) else None)
        else:
            result = None
        memo[value] = result
        return result
    operands = tuple(visit(a) for a in read.args[2:])
    if any(a is None for a in operands):
        return None
    return (read.args[1], read.type, read.attrs, operands)


def unchanged_since(driver, previous, current):
    """Prove the effect chain, including writes handled by fused lowerings."""
    pending, seen, reached = [current.args[0]], set(), False
    root = _root(driver, previous.args[1])
    while pending:
        value = pending.pop()
        if value is previous:
            reached = True
            continue
        if value in seen:
            continue
        seen.add(value)
        if len(seen) > 512 or value.op in {"loop_result", "while_result", "conditional_result"}:
            return False
        if value.op.startswith("memory_") and value.op not in {"memory_token", "memory_anchor"}:
            if value.op != "memory_read" and _root(driver, value.args[1]) in (None, root):
                return False
            pending.append(value.args[0])
        elif value.op not in {"buffer_input", "axis_extent", "axis_indices"}:
            pending.extend(value.args)
    return reached


def lower(function):
    @wraps(function)
    def call(driver, node):
        saved = getattr(driver, "_read_snapshots", None)
        if saved is None:
            return function(driver, node)
        root = _root(driver, node.args[1])
        if node.op != "memory_read":
            # Even a masked/no-op write is a conservative invalidation. Atomic
            # operations are never cached; unknown roots invalidate all facts.
            if root is None:
                saved.clear()
            else:
                for key in tuple(saved):
                    if key[0] == root:
                        del saved[key]
            return function(driver, node)
        signature = _signature(driver, node) if root is not None else None
        key = (root, signature) if signature is not None else None
        before = saved.get(key) if key is not None else None
        if before is not None:
            previous, storage = before
            if (driver.materialized.get(previous) == storage
                    and previous not in driver.filling_materialized
                    and storage[0] not in driver.workspace_rotations
                    and unchanged_since(driver, previous, node)):
                body = []
                # Keep the original ordering dependency. The first successful
                # identical read already established all bounds/status checks.
                driver.expression(node.args[0], (), body, {})
                driver.materialized[node] = storage
                return body
        body = function(driver, node)
        storage = driver.materialized.get(node)
        if (key is not None and storage is not None
                and storage[1] == node.dtype.value
                and storage[0] not in driver.workspace_rotations):
            # Bounded compiler bookkeeping; no graph/tensor values survive
            # this region and nothing is cached across runtime invocations.
            if len(saved) >= 64:
                saved.pop(next(iter(saved)))
            saved[key] = (node, storage)
        return body
    return call
