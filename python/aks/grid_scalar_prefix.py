"""Share eager immutable scalar loop results within a grid owner's invocation.

The surrounding shared-read proof establishes safe immutable references in
every branch. Only unconditional root loops are extracted here: speculative
branch arithmetic and cross-invocation memoization are deliberately excluded.
"""
from dataclasses import replace
import math

from .access import input_accesses
from .control_flow import for_loop, loop_key, loop_region
from .ir import Kernel, as_tensor
from .lowering import Instruction


_CONTROL = {'loop_result', 'conditional_result', 'while_result'}
_FORBIDDEN = _CONTROL | {'assertion', 'memory_write', 'matmul',
                         'batched_matmul', 'block_scaled_matmul'}


def _immutable_value(root):
    """Remove ordering tokens only after the surrounding access proof succeeds."""
    memo = {}

    def visit(node):
        if node not in memo:
            if node.op == 'after':
                value = visit(node.args[1])
            elif node.op in {'memory_token', 'memory_anchor'}:
                value = as_tensor(0, 'i32')
            elif node.op == 'memory_read':
                value = replace(node, args=(as_tensor(0, 'i32'),
                                            *(visit(a) for a in node.args[1:])))
            else:
                value = replace(node, args=tuple(visit(a) for a in node.args)) if node.args else node
            memo[node] = value
        return memo[node]

    return visit(root)


def scalar_value(node):
    """Rebuild one scalar recurrence with the same arithmetic and loop order."""
    body = loop_region(node)
    count = node.attr('state_count')
    if any(n.op in _FORBIDDEN or n.op.startswith('atomic_') for n in body.semantic_nodes):
        return None
    scalars = [i for i, n in enumerate(body.outputs) if not n.shape and n.dtype.value == 'f32']
    if len(scalars) != 1:
        return None
    index = scalars[0]
    if any(i != index and out.op not in {'memory_token', 'memory_anchor'}
           for i, out in enumerate(body.outputs)):
        return None
    result = _immutable_value(body.outputs[index])
    core = Kernel('scalar_prefix_body', result)
    if not any(n.op == 'memory_read' for n in core.nodes):
        return None
    parameters = {n.attr('name'): n for n in core.inputs}
    if any(name.startswith('state_') and name != f'state_{index}' for name in parameters):
        return None
    captures = tuple(n for n in core.inputs if n.attr('name').startswith('capture_'))
    actual = tuple(_immutable_value(node.args[count + 1 + int(n.attr('name').split('_')[-1])])
                   for n in captures)
    if any(n.op in _FORBIDDEN or n.op == 'memory_read'
           for a in actual if a.op != 'buffer_input'
           for n in Kernel('prefix_capture', a).semantic_nodes):
        return None
    initial = _immutable_value(node.args[1 + index])
    if any(n.op not in {'constant', 'constant_table', 'reshape', 'cast', 'broadcast_to'}
           for n in Kernel('prefix_initial', initial).nodes):
        return None

    def step(iv, state, *values):
        memo = dict(zip(captures, values))
        if 'iteration' in parameters:
            memo[parameters['iteration']] = iv
        if f'state_{index}' in parameters:
            memo[parameters[f'state_{index}']] = state

        def rebuild(n):
            if n not in memo:
                memo[n] = replace(n, args=tuple(rebuild(a) for a in n.args)) if n.args else n
            return memo[n]

        return rebuild(result)

    return for_loop(_immutable_value(node.args[0]), initial, step, captures=actual), index


def extend(kernel, grid, records, domain_axes):
    """Extend an already proved shared-read plan; retain owner-local execution."""
    from .grid_shared_packing import SharedRead, _plan_loop
    if not records or not domain_axes or any(a.read and a.write for a in input_accesses(kernel)):
        return records
    roots = {loop_key(n): n for n in kernel.nodes if n.op == 'loop_result'}
    result = list(records)
    for node in roots.values():
        notes = []
        _plan_loop(Kernel('prefix_bounds', node), grid, node, diagnostics=notes, floating=True)
        if notes:
            continue
        candidate = scalar_value(node)
        if candidate is None:
            continue
        value, index = candidate
        inputs = Kernel('prefix', value).inputs
        if any(n.op == 'input' and not n.attr('name').startswith('_aks_grid_id_') for n in inputs):
            continue
        axes = tuple(a for a in range(len(grid)) if any(
            n.attr('name') == f'_aks_grid_id_{a}' for n in inputs))
        if (not set(domain_axes).issubset(axes)
                or math.prod(grid) // max(1, math.prod(grid[a] for a in axes)) < 2):
            continue
        result.append(SharedRead(node, None, value, axes, False, 1,
            tuple(grid[a] for a in axes), inputs, scope=node.attr('body'), scalar_index=index))
    return tuple(result)


def producer(record, target):
    from .schedule import Schedule
    from .sve_reduction import SVEReductionLowerer
    lowerer = SVEReductionLowerer(Kernel('shared_scalar_prefix', record.value),
        Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1),
                 workspace_reuse=True, state_rotation=True), target)
    slot = lowerer.reserve_workspace(64, pinned=True)
    body = [Instruction('workspace_begin', attrs={'buffer': slot})]
    body += lowerer.materialize_nodes(lowerer.kernel.nodes, outputs=lowerer.kernel.outputs)
    value = lowerer.expression(lowerer.kernel.outputs[0], (), body, {})
    pg = lowerer.emit(body, 'arm_predicate', 'vpred', lowerer.const(body, 1))
    vector = lowerer.emit(body, 'arm_splat', 'vf32', value)
    offset = lowerer.workspace_base(body, slot, unit=4)
    body.append(Instruction('arm_workspace_store', args=(pg, offset, vector)))
    program = lowerer.make_program(body, lowerer.packing())
    allocation = next(a for a in program.workspace_plan['allocations'] if a['base'] == slot)
    if allocation['offset'] != 0:
        raise ValueError('shared scalar result must begin its preparation slot')
    record.bytes = (program.workspace_bytes + 63) // 64 * 64
    record.scalar_program = replace(program, workspace_bytes=record.bytes, sve_bits=target.sve_bits)
    return record.scalar_program


def initialize(lowerer, records, target):
    lowerer.scalar_prefix_records = {r.scope: r for r in records if r.scalar_index is not None}
    lowerer.scalar_prefix_slots = {}
    if lowerer.scalar_prefix_records and not lowerer.region_vectorize:
        raise ValueError('shared scalar preparation requires vectorized regions')
    for record in lowerer.scalar_prefix_records.values():
        producer(record, target)


def lower_loop(lowerer, node):
    l = lowerer
    record = l.scalar_prefix_records.get(node.attr('body')) if l.shared_loop_scope is None else None
    if record is None:
        return None
    body = []
    if record.scope not in l.scalar_prefix_slots:
        slot = l.reserve_workspace(record.bytes * l.read_count(record), pinned=True)
        l.shared_slots[slot] = record, None
        l.scalar_prefix_slots[record.scope] = slot
    slot = l.scalar_prefix_slots[record.scope]
    if node.attr('output_index') == record.scalar_index:
        base = l.workspace_base(body, slot)
        offset = l.emit(body, 'idiv', 'i64', base, l.const(body, 4))
        pg = l.emit(body, 'arm_predicate', 'vpred', l.const(body, 1))
        vector = l.emit(body, 'arm_workspace_load', 'vf32', pg, offset, splat=False)
        l.region_values[node] = l.emit(body, 'arm_extract', 'f32', pg, vector)
    else:
        l.region_values[node] = l.const(body, 0, 'i32')
    return body
