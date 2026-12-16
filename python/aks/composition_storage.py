"""Reuse whole-stage scratch only across proven composition dependencies."""

import math
from dataclasses import replace

from .access import input_accesses
from .graph import _dependency_plan


def _permuted_left_layout(plan, cache_bytes, allow_host_queries):
    """Publish private permutations along the consumer's unit-stride axis."""
    if plan.column_major:
        return plan
    private = set(plan.intermediate_ids)
    candidates = set()
    for stage in plan.stages:
        if (stage.schedule.matrix_engine != 'sve' or stage.schedule.output_layout != 'strided'
                or len(stage.outputs) != 1 or stage.outputs[0] not in private):
            continue
        out, = stage.kernel.outputs
        if out.op != 'reshape' or len(out.shape) != 2 or out.dtype.value != 'f32':
            continue
        view = out.args[0]
        if (view.op == 'transpose' and view.args[0].op == 'input'
                and view.attr('axes')[0] == len(view.shape) - 1
                and out.shape[0] == view.shape[0] and out.shape[0] >= plan.target.sve_bits // 32
                and out.shape[1] > 1):
            candidates.add(stage.outputs[0])
    if not candidates:
        return plan
    if cache_bytes is None and allow_host_queries:
        from .cache_locality import private_l2_bytes
        cache_bytes = private_l2_bytes(plan.target)
    if not cache_bytes:
        return plan

    def local_product(v, value):
        if v.op != 'matmul' or v.args[0] is not value or v.args[1] is value:
            return False
        # A streamed right operand displaces the private permutation before
        # reuse. In that case leave packing to the matrix stage.
        footprint = sum(math.prod(x.shape) * x.dtype.itemsize for x in (*v.args, v))
        return footprint <= cache_bytes

    chosen = set()
    for stage in plan.stages:
        for name, node in stage.inputs:
            if node not in candidates:
                continue
            value = next(v for v in stage.kernel.inputs if v.attr('name') == name)
            consumers = [v for v in stage.kernel.nodes if value in v.args]
            if (stage.schedule.matrix_engine == 'sme' and consumers
                    and all(local_product(v, value) for v in consumers)):
                chosen.add(node)
            else:
                candidates.discard(node)
    layouts = tuple(sorted(chosen & candidates))
    return replace(plan, column_major=layouts) if layouts else plan


def _private_pitch(plan, node_id):
    """Break repeated page offsets for long unit-stride RHS panels on LX2."""
    node = plan.kernel.nodes[node_id]
    if (len(node.shape) != 2 or node.dtype.value != 'f32' or node_id in plan.column_major):
        return None
    rows, columns = node.shape
    pitch = columns * node.dtype.itemsize
    # Limit padding to one vector per sixteen. A stride that visits at
    # most four offsets in a 4 KiB region is especially prone to aliasing.
    line = plan.target.sme_bits // 8
    if rows < 4 * (line // node.dtype.itemsize) or pitch < 16 * line or math.gcd(pitch, 4096) < 1024:
        return None
    owner = next((s for s in plan.stages if node_id in s.outputs), None)
    if (not owner or owner.schedule.matrix_engine != 'sve'
            or owner.schedule.output_layout != 'strided' or len(owner.outputs) != 1):
        return None
    used = False
    for stage in plan.stages:
        for name, child in stage.inputs:
            if child != node_id:
                continue
            if stage.schedule.matrix_engine != 'sme':
                return None
            value = next(v for v in stage.kernel.inputs if v.attr('name') == name)
            uses = [v for v in stage.kernel.nodes if value in v.args]
            if not uses or any(v.op != 'matmul' or v.args[1] is not value or v.args[0] is value for v in uses):
                return None
            used = True
    return pitch + line if used else None


def default_scratch(plan, *, cache_bytes=None, allow_host_queries=False):
    """Use the validated LX2 placement policy for ordinary automatic JIT plans."""
    if plan.target.sve_bits != 512 or plan.target.sme_bits != 512 or len(plan.stages) < 2:
        return plan
    plan = _permuted_left_layout(plan, cache_bytes, allow_host_queries)
    # Grid bundles use contiguous temporaries. Only automatic non-grid plans
    # select private pitches, once, before comparing workspace lifetimes.
    pitches = tuple((i, pitch) for i in plan.intermediate_ids if (pitch := _private_pitch(plan, i)))
    if pitches or plan._row_pitches:
        plan = replace(plan, _row_pitches=pitches)
    candidate = replace(plan, _reuse_scratch=True)
    return candidate if candidate.workspace_bytes < plan.workspace_bytes else plan


def stage_dependencies(plan):
    """External aliases can add edges on binding, but cannot remove these edges."""
    count = len(plan.stages)
    edges, producers = {}, {}
    for source, target in plan.dependencies:
        if (type(source) is not int or type(target) is not int
                or not 0 <= source < count or not 0 <= target < count or source == target):
            raise ValueError('invalid composition dependency')
        edges.setdefault((source, target), set()).add('explicit')
    for index, stage in enumerate(plan.stages):
        access = {a.name: a for a in input_accesses(stage.kernel)}
        for name, node in stage.inputs:
            mode = access[name]
            if node in producers and (mode.read or mode.write) and math.prod(plan.kernel.nodes[node].shape):
                edges.setdefault((producers[node], index), set()).add('nonempty-stage-value')
        for node in stage.outputs:
            producers[node] = index
    return _dependency_plan(count, edges)


def scratch_layout(plan):
    """Colour complete call lifetimes, without changing their execution order.

    Sharing in reverse declaration order is excluded: the bound-call hazard
    planner preserves lexical order for scratch conflicts. Empty tensor values
    alone do not order calls. Sizes include all private child launch storage.
    """
    original = plan.estimate.workspace_offsets, plan.estimate.workspace_bytes
    sizes = tuple(m.workspace_bytes for m in plan.estimate.members)
    if len(sizes) < 2 or not any(sizes):
        return original
    dependencies = stage_dependencies(plan)
    parents = [[] for _ in sizes]
    for edge in dependencies.edges:
        parents[edge.target].append(edge.source)
    ancestors = [0]*len(sizes)
    for stage in dependencies.stages:
        for node in stage:
            for parent in parents[node]:
                ancestors[node] |= (1 << parent) | ancestors[parent]

    def ordered(a, b):
        first, last = sorted((a, b))
        return bool(ancestors[last] & (1 << first))

    offsets = {}
    for node in sorted(range(len(sizes)), key=lambda i: (-sizes[i], i)):
        offset = 0
        if sizes[node]:
            occupied = sorted((base, base+sizes[other]) for other, base in offsets.items()
                              if sizes[other] and not ordered(node, other))
            for start, stop in occupied:
                if offset+sizes[node] <= start:
                    break
                if offset < stop:
                    offset = (stop+63)//64*64
        offsets[node] = offset
    if getattr(plan, '_compact_storage', True):
        from .storage_placement import compact_offsets
        adjacent = {i: {j for j in range(len(sizes)) if i != j and sizes[j] and not ordered(i, j)}
                    for i in range(len(sizes))}
        offsets = compact_offsets(dict(enumerate(sizes)), adjacent, offsets)
    capacity = (max((offsets[i]+size for i, size in enumerate(sizes)), default=0)+63)//64*64
    if capacity >= original[1]:
        return original
    return tuple(offsets[i] for i in range(len(sizes))), capacity
