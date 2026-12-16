"""Rejected readonly-forwarding experiment; never installed by normal builds."""
from contextlib import contextmanager
import math
from unittest.mock import patch

from aks.lowering import Instruction
from aks.reference_memory import VECTOR_TYPES
from aks.partition import POINTWISE
from aks.sve_reduction import SVEReductionLowerer


def single_pass_reference_reads(kernel):
    """Read-only snapshots with one shape-preserving consumer traversal."""
    from aks.source_memory import accesses
    from aks.reference_views import reference_root
    if any(node.op in {'loop_result', 'while_result', 'conditional_result'} for node in kernel.nodes):
        return frozenset()
    effects = accesses(kernel)
    users = {node: set() for node in kernel.nodes}
    for node in kernel.nodes:
        if node.op == 'memory_token':
            continue
        arguments = node.args[1:] if node.op == 'after' else node.args
        for arg in arguments:
            users[arg].add(node)
    outputs, selected = set(kernel.outputs), set()
    for read in kernel.nodes:
        if read.op != 'memory_read' or not read.shape:
            continue
        source = reference_root(read.args[1])
        if effects.get(source.attr('name')) != (True, False):
            continue
        current = read
        for _ in range(96):
            consumers = users[current]
            if current in outputs:
                if not consumers:
                    selected.add(read)
                break
            if len(consumers) != 1:
                break
            consumer = next(iter(consumers))
            if consumer.op == 'memory_write':
                from aks.source_memory import memory_shape
                if (consumer.args[3] == current and memory_shape(consumer.args[2:]) == read.shape
                        and current not in (*consumer.args[2:3], *consumer.args[4:])):
                    selected.add(read)
                break
            if consumer.op in {'sum', 'min', 'max'}:
                if consumer.attr('axis') == len(current.shape) - 1:
                    selected.add(read)
                break
            if consumer.op not in POINTWISE or consumer.shape != read.shape:
                break
            current = consumer
    return frozenset(selected)


def eligible(lowerer, node):
    from aks.sve_reference import _reference_path, _increments
    selected = getattr(lowerer, '_single_pass_reference_reads', None)
    if selected is None:
        selected = lowerer._single_pass_reference_reads = single_pass_reference_reads(lowerer.kernel)
    if node not in selected or node.dtype.value not in VECTOR_TYPES or _reference_path(lowerer, node.args[1]) is None:
        return False
    if any(type(extent) is not int for extent in node.shape) or not 0 < node.shape[-1] < (1 << 31):
        return False
    # Without an affine row bound, preflight repeats an entire indirect-index
    # traversal. Keep the snapshot until that case has a profitable lowering.
    if _increments(lowerer).increment(node.args[2], len(node.args[2].shape) - 1) is None:
        return False
    # Re-evaluated address/mask/padding operands must not depend on snapshots,
    # region state, checks or mutable references of their own.
    allowed = {'input', 'constant', 'arange', 'axis_extent', 'axis_indices',
               'reshape', 'transpose', 'index', 'broadcast_to', 'add', 'sub',
               'mul', 'lt', 'le', 'gt', 'ge', 'eq', 'ne', 'select',
               'logical_and', 'logical_or', 'logical_xor', 'logical_not'}
    pending, seen = list(node.args[2:]), set()
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        if len(seen) > 256:
            return False
        if value.op == 'after':
            pending.append(value.args[1])
            continue
        if value.op not in allowed:
            return False
        if value.op not in {'axis_extent', 'axis_indices'}:
            pending.extend(value.args)
    return True


def _operand(lowerer, read, value, indices, axis, predicate, body):
    from aks.sve_reference import vector_operand
    shift = len(read.shape) - len(value.shape)
    return vector_operand(lowerer, value, indices[shift:], axis - shift if axis >= shift else -1,
                          predicate, body)


def preflight(lowerer, node):
    """Validate all active indices before any later caller-visible effect."""
    from aks.atomic_memory import ATOMIC_BOUNDS_STATUS
    from aks.sve_reference import _vector_bounds, _version_operands, _increments
    body, rows, step = [], [], []
    lowerer.expression(node.args[0], (), body, {})
    row, chunk = lowerer.value('i64'), lowerer.value('i64')
    coordinates = lowerer.unravel(node.shape[:-1], row, rows)
    column = lowerer.binary(step, 'mul', chunk, lowerer.const(step, lowerer.lanes))
    coordinates = (*coordinates, column)
    pg = lowerer.emit(step, 'arm_predicate', 'vpred',
        lowerer.binary(step, 'sub', lowerer.const(step, node.shape[-1]), column))
    mask = _operand(lowerer, node, node.args[-2], coordinates, len(node.shape) - 1, pg, step)
    mask = lowerer.emit(step, 'arm_logical_and', 'vpred', pg, pg, mask)
    index = _operand(lowerer, node, node.args[2], coordinates, len(node.shape) - 1, mask, step)
    valid = _vector_bounds(lowerer, index, mask, math.prod(node.args[1].shape), step)
    step.append(Instruction('check', args=(valid,), attrs={'status': ATOMIC_BOUNDS_STATUS}))
    checks = Instruction('for', attrs={'iv': chunk,
        'extent': (node.shape[-1] + lowerer.lanes - 1) // lowerer.lanes}, body=step)
    index_node = node.args[2]
    increment = _increments(lowerer).increment(index_node, len(index_node.shape) - 1)
    first_coordinates = (*coordinates[:-1], lowerer.const(rows, 0))
    first = lowerer.cast(rows, lowerer.expression(index_node,
        lowerer.broadcast_indices(rows, first_coordinates, index_node.shape), rows, {}), 'i64')
    last = lowerer.binary(rows, 'add', first, lowerer.const(rows, increment * (node.shape[-1] - 1)))
    low, high = (first, last) if increment >= 0 else (last, first)
    inside = lowerer.emit(rows, 'logical_and', 'bool',
        lowerer.emit(rows, 'ge', 'bool', low, lowerer.const(rows, 0)),
        lowerer.emit(rows, 'lt', 'bool', high, lowerer.const(rows, math.prod(node.args[1].shape))))
    # Mathematical i64 endpoints inside the logical domain also exclude INT32
    # wrap between them. Otherwise keep active-lane checks in their old order.
    needs_checks = lowerer.emit(rows, 'logical_not', 'bool', inside)
    rows.append(Instruction('if', args=(needs_checks,), body=[checks]))
    body.append(Instruction('for', attrs={'iv': row, 'extent': math.prod(node.shape[:-1])}, body=rows))
    lowerer.forwarded_reference_reads.add(node)
    return _version_operands(lowerer, body)


def vector_read(lowerer, node, indices, axis, predicate, body):
    from aks.sve_reference import _reference_path, _map_view_indices, _increments
    source, chain = _reference_path(lowerer, node.args[1])
    mask = _operand(lowerer, node, node.args[-2], indices, axis, predicate, body)
    mask = lowerer.emit(body, 'arm_logical_and', 'vpred', predicate, predicate, mask)
    if node.dtype.value in {'f16', 'bf16'}:
        from aks.sve_half_memory import read_value
        value = node.args[-1]
        shift = len(node.shape) - len(value.shape)
        fallback = read_value(lowerer, value, indices[shift:], axis - shift if axis >= shift else -1,
                              predicate, body)
    else:
        fallback = _operand(lowerer, node, node.args[-1], indices, axis, predicate, body)
    active = lowerer.emit(body, 'arm_any', 'bool', mask)
    nested = []
    remapped = any(view.op != 'buffer_reshape' for view in chain)
    index_node = node.args[2]
    index_axis = axis - len(node.shape) + len(index_node.shape) if axis >= 0 else -1
    contiguous = not remapped and _increments(lowerer).increment(index_node, index_axis) == 1
    index = _operand(lowerer, node, index_node, indices, axis, predicate if contiguous else mask, nested)
    if remapped:
        index = _map_view_indices(lowerer, chain, index, mask, nested)
    attrs = {'input': lowerer.buffer_refs[source].slot, 'storage': node.dtype.value}
    extra = ()
    if contiguous:
        first = lowerer.emit(nested, 'arm_predicate', 'vpred', lowerer.const(nested, 1))
        origin = lowerer.emit(nested, 'arm_extract', 'i32', first, index)
        extra = (lowerer.cast(nested, origin, 'i64'),)
        attrs['contiguous'] = True
    loaded, result = lowerer.value(VECTOR_TYPES[node.dtype.value]), lowerer.value(VECTOR_TYPES[node.dtype.value])
    nested.append(Instruction('reference_vector_read', loaded, (mask, index, fallback, *extra), attrs))
    body.append(Instruction('if_value', result, (active, loaded, fallback), body=nested))
    return result


def scalar_read(lowerer, node, indices, body):
    predicate = lowerer.emit(body, 'arm_predicate', 'vpred', lowerer.const(body, 1))
    value = vector_read(lowerer, node, indices, -1, predicate, body)
    if node.dtype.value == 'bool':
        value = lowerer.emit(body, 'arm_logical_and', 'vpred', predicate, predicate, value)
        return lowerer.emit(body, 'arm_any', 'bool', value)
    scalar = lowerer.emit(body, 'arm_extract', 'f32' if node.dtype.floating else 'i32', predicate, value)
    return lowerer.cast(body, scalar, node.dtype.value)


class ForwardingLowerer(SVEReductionLowerer):
    def __init__(self, *args, **kwargs):
        self.forwarded_reference_reads = set()
        super().__init__(*args, **kwargs)

    def expression(self, node, indices, body, cache):
        if node.op == 'memory_token' and node.args[0] in self.forwarded_reference_reads:
            return self.const(body, 0, 'i32')
        if node in self.forwarded_reference_reads:
            return scalar_read(self, node, indices, body)
        return super().expression(node, indices, body, cache)

    def lower_masked_memory(self, node):
        if node.op == 'memory_read' and node.shape and math.prod(node.shape) and eligible(self, node):
            return preflight(self, node)
        return super().lower_masked_memory(node)

    def vector_expression(self, node, indices, axis, predicate, body, cache):
        if node not in self.forwarded_reference_reads or node in self.row_cache_values:
            return super().vector_expression(node, indices, axis, predicate, body, cache)
        group_key = self.group_key(node, indices, axis)
        if group_key in cache:
            return cache[group_key]
        if axis >= 0 and node.shape[axis] == 1:
            axis = -1
        key = (node, tuple(0 if dim == 1 else index.name for dim, index in zip(node.shape, indices)), axis)
        if key in cache:
            return cache[key]
        indices = tuple(self.const(body, 0) if dim == 1 else index for dim, index in zip(node.shape, indices))
        from aks.sve_lane_group import prime_lane_reads
        prime_lane_reads(self, node, indices, axis, predicate, body, cache)
        value = vector_read(self, node, indices, axis, predicate, body)
        cache[key] = value
        return value


@contextmanager
def candidate():
    """Install only in isolated test/benchmark compilation scopes."""
    from aks import sve_reference
    def frontier(function):
        def wrapped(lowerer, node, **kwargs):
            saved = lowerer.materialized
            # These two analyses only inspect membership, never storage offsets.
            lowerer.materialized = {**saved, **dict.fromkeys(getattr(lowerer, 'forwarded_reference_reads', ()))}
            try:
                return function(lowerer, node, **kwargs)
            finally:
                lowerer.materialized = saved
        return wrapped
    with patch('aks.sve_reduction.SVEReductionLowerer', ForwardingLowerer), \
            patch('aks.sve_reference._safe_expression', frontier(sve_reference._safe_expression)), \
            patch('aks.sve_reference._operand_views', frontier(sve_reference._operand_views)):
        yield
