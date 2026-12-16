"""Keep pure row-local expression islands bounded inside structured regions."""

from dataclasses import replace
import math

from .ir import Kernel, input_tensor
from .lowering import Instruction, Lowerer
from .sve_reduction import SVEReductionLowerer
from .sve_reduction_group import _PURE, horizontal_values
from .sve_row_cache import RowCache, cached_row_nodes
from .sve_row_fusion import row_fusion_shape


_REDUCTIONS = frozenset({'sum', 'min', 'max'})


class RowIsland:
    """Use the parent's allocation/SSA identities, but private expression facts."""

    group_key = staticmethod(SVEReductionLowerer.group_key)
    linear_offset = SVEReductionLowerer.linear_offset
    reassociated_sum = SVEReductionLowerer.reassociated_sum
    group_anchor = SVEReductionLowerer.group_anchor
    group_expressions = SVEReductionLowerer.group_expressions

    def __init__(self, driver, kernel, leaves, groups):
        self.driver, self.kernel, self.leaves = driver, kernel, leaves
        self.schedule = driver.schedule
        self.materialized, self.region_values, self.row_cache_values = {}, {}, {}
        self.filling_materialized = frozenset()
        self._row_reduction_groups = groups

    def __getattr__(self, name):
        return getattr(self.driver, name)

    def vector_expression(self, node, indices, axis, predicate, body, cache):
        if node in self.leaves:
            return self.driver.vector_expression(self.leaves[node], indices, axis, predicate, body, cache)
        return SVEReductionLowerer.vector_expression(self, node, indices, axis, predicate, body, cache)

    def expression(self, node, indices, body, cache):
        if node in self.leaves:
            return self.driver.expression(self.leaves[node], indices, body, cache)
        return Lowerer.expression(self, node, indices, body, cache)

    def reserve_workspace(self, size, *, pinned=False):
        # Unlike whole-kernel row caches, this slot dies at the island boundary.
        return self.driver.reserve_workspace(size)

    def reduction_values(self, group, coordinates, body):
        node = group[0]
        if len(group) == 1 and node.op == 'sum' and dict(node.attrs).get('order') == 'reassociated':
            # Retain the wider singleton tree; shared groups own their lanes.
            indices = coordinates + ((self.const(body, 0),) if node.attr('keepdims') else ())
            return (self.reassociated_sum(node, indices, body),)
        return horizontal_values(self, group, coordinates, body)


def lower_island(driver, groups, start, outputs, shared, *, once=(), retained=(), destinations=()):
    """Return emitted instructions and consumed nodes, or keep ordinary lowering.

    Effects and other materializations terminate the island. Only full-demand,
    coordinate-proven row consumers can replace internal full-tensor caches.
    """
    if not destinations or not driver.region_vectorize or groups[start][0].op not in _REDUCTIONS:
        return None
    excluded = set(once) | set(retained)
    first = groups[start][0]
    shape = first.args[0].shape
    if len(shape) < 2 or math.prod(shape[:-1]) <= 1 or not shape[-1]:
        return None
    prefix, width = shape[:-1], shape[-1]
    pending_nodes = {n for group in groups[start:] for n in group}
    preceding = {n for group in groups[:start] for n in group}
    bound_dependencies = set()

    def compatible(node):
        return (node.op in _REDUCTIONS and node.dtype.value == 'f32'
                and node.args[0].shape == shape and node.attr('axis') == len(shape)-1)

    def completed(token):
        if token in driver.region_values or token.op in {'memory_anchor', 'constant'}:
            return True
        # Loop-carried effect tokens are initialized before entering the body.
        # A reserved slot for a future producer is not a completed dependency.
        if (token in driver.materialized and token not in pending_nodes
                and (token.op == 'input' or token in preceding)):
            bound_dependencies.add(token)
            return True
        if token.op == 'memory_token':
            return completed(token.args[0])
        if token.op == 'after':
            return all(completed(a) for a in token.args)
        return False

    def pure(node):
        return node.op in _PURE or (node.op == 'after' and completed(node.args[0]))

    selected, stop = [], start
    for group in groups[start:]:
        if any(n in excluded or (n.op in _REDUCTIONS and not compatible(n))
               or (n.op not in _REDUCTIONS and (not pure(n) or n in driver.materialized))
               for n in group):
            break
        selected.extend(group)
        stop += 1
    reductions = {n for n in selected if n.op in _REDUCTIONS}
    if not reductions:
        return None

    # Do not infer completion from a reserved slot: only nodes preceding this
    # island and the driver's already-bound states are legal snapshot leaves.
    members, expanded = set(selected), set()
    def expand(node):
        if node in expanded:
            return
        expanded.add(node)
        if node in reductions:
            for arg in node.args:
                expand(arg)
        elif node not in driver.materialized and pure(node) and node.op not in {'input', 'constant', 'arange'}:
            if node in excluded:
                return
            members.add(node)
            for arg in (node.args[1:] if node.op == 'after' else node.args):
                expand(arg)
    for node in selected:
        expand(node)
    outside = [n for i, group in enumerate(groups) if not start <= i < stop for n in group if n not in members]
    escaped = set(outputs) & members
    escaped.update(a for n in outside for a in n.args if a in members)
    exports = tuple(n for n in dict.fromkeys(n for group in groups for n in group) if n in escaped)
    if not exports or any(n.dtype.value not in {'f32', 'f16', 'bf16'}
                          or n.shape not in (shape, prefix, prefix + (1,)) for n in exports):
        return None
    memo, leaves = {}, {}
    def clone(node):
        if node in memo:
            return memo[node]
        if node in members:
            if node.op == 'after' and completed(node.args[0]):
                result = clone(node.args[1])
            elif node.op not in _PURE | _REDUCTIONS:
                raise ValueError('effect inside row island')
            else:
                result = replace(node, args=tuple(clone(a) for a in node.args))
        elif node.op in {'constant', 'arange'}:
            result = node
        elif node.op == 'input' or (node not in pending_nodes and
                (node in driver.materialized or node in driver.region_values)):
            result = input_tensor('row_leaf_' + str(len(leaves)), node.shape, node.dtype)
            leaves[result] = node
        else:
            raise ValueError('unavailable row island dependency')
        memo[node] = result
        return result
    try:
        kernel = Kernel('bounded_row_island', tuple(clone(n) for n in exports))
    except ValueError:
        return None
    if row_fusion_shape(kernel) != shape or not reductions <= memo.keys():
        return None
    reduction_groups = tuple(tuple(memo[n] for n in group) for group in groups[start:stop]
                             if group[0].op in _REDUCTIONS)
    island = RowIsland(driver, kernel, leaves, reduction_groups)
    required = {memo[n] for n in set(shared) & members - escaped if n in memo}
    # Full-tensor retention and row-local reuse have different storage costs.
    # Keep existing replacements stable; new regions must have an actual reload
    # of an internal costly value under the row-cache byte budget.
    caches = cached_row_nodes(island, demand=not bool(required), peak=False, cost=False,
                              allow_reassociated=True)
    internal = {memo[n] for n in members - escaped if n in memo}
    if not (internal & set(caches)) or not required <= set(caches):
        return None
    sums = tuple(n for n in reductions if n.op == 'sum')
    # New cache opportunities can shorten the independent work available to
    # hide ordered accumulation latency. Keep that schedule unchanged until
    # it has a profitable ordered implementation, even when fusion is legal.
    if not required and any(dict(n.attrs).get('order') != 'reassociated' for n in sums):
        return None
    # Newly exposed effect-bound regions need a profitable ordered schedule
    # before promotion. Reassociated sums already compose with the row cache.
    if bound_dependencies and (not sums or any(dict(n.attrs).get('order') != 'reassociated' for n in sums)):
        return None

    body, rows = [], []
    destinations = dict(destinations)
    for node in exports:
        if node in destinations:
            driver.materialized[node] = driver.materialized[destinations[node]]
        driver.reserve_materialized(node)
        body.append(driver.workspace_begin(node))
    from .sve_row_island_interleave import lower as interleave_island
    ordered = all(dict(n.attrs).get('order') != 'reassociated' for group in reduction_groups for n in group)
    interleaved = (interleave_island(driver, kernel, leaves, reduction_groups, caches, exports, shape)
                   if ordered and len(shape) == 2 else None)
    if interleaved is not None:
        return body + interleaved, members
    row = driver.value('i64')
    coordinates = (row,) if len(shape) == 2 else driver.unravel(prefix, row, rows)
    cache = RowCache(island, shape, caches)
    body.extend(Instruction('workspace_begin', attrs={'buffer': slot})
                for slot in dict.fromkeys(entry[0] for entry in cache.slots.values()))
    cache.install()
    try:
        for group in reduction_groups:
            with cache.consumer(tuple(n.args[0] for n in group)):
                values = island.reduction_values(group, coordinates, rows)
            island.region_values.update(zip(group, values))
        for source, destination in zip(kernel.outputs, exports):
            full = source.shape == shape
            columns, chunk = [], driver.value('i64')
            col = driver.binary(columns, 'mul', chunk, driver.const(columns, driver.lanes)) if full else driver.const(columns, 0)
            count = driver.binary(columns, 'sub', driver.const(columns, width), col) if full else driver.const(columns, 1)
            predicate = driver.emit(columns, 'arm_predicate', 'vpred', count)
            indices = coordinates + ((col,) if len(source.shape) == len(shape) else ())
            with cache.consumer((source,)):
                value = island.vector_expression(source, indices, len(shape)-1 if full else -1, predicate, columns, {})
            offset = driver.linear_offset(destination.shape, indices, columns,
                                          driver.materialized[destination][0] // 4)
            columns.append(Instruction('arm_workspace_store', args=(predicate, offset, value)))
            if full:
                rows.append(Instruction('for', attrs={'iv': chunk, 'extent': math.ceil(width / driver.lanes)}, body=columns))
            else:
                rows.extend(columns)
    finally:
        cache.restore()
    body.append(Instruction('for', attrs={'iv': row, 'extent': math.prod(prefix),
                                         'bounded_row_island': len(caches)}, body=rows))
    return body, members
