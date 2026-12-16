"""Immutable FP32 snapshots for owner-local shared matrix operands."""
from dataclasses import replace
import math

from .ir import Kernel, input_tensor
from .lowering import Instruction as I
from .region_sme import RegionSMELowerer


def panel_width(record, target):
    """Use one complete SVE vector per shared left-operand panel."""
    shape = record.value.shape
    if (record.layout is not None
            and record.value.dtype.value == 'f32' and record.layout.axis == 0
            and target.sve_bits == target.sme_bits == 512 and len(shape) == 2
            and shape[0] >= 32 and shape[0] % 16 == 0):
        return 16
    return 0


def configure_panels(driver, child, product):
    child.shared_float_panel_widths = {
        axis: entry[2] for axis, operand in enumerate(product.args)
        if (entry := getattr(driver, 'shared_floating', {}).get(operand)) is not None
        and entry[1] == axis and len(entry) == 3 and entry[2]
    }


def load_panel(child, node, indices, axis, predicate, body):
    width = getattr(child, 'shared_float_panel_widths', {}).get(axis)
    if width is None:
        return None
    from .fp32_panel_reads import panel_offset
    base = child.emit(body, 'idiv', 'i64', child.operand_bases[axis], child.const(body, 4))
    row, column = (indices[1], indices[0]) if axis == 0 else indices
    offset = panel_offset(child, body, base, node.shape[1-axis], width, row, column)
    return child.emit(body, 'arm_workspace_load', 'vf32', predicate, offset, splat=False)


def lower_read(driver, node):
    selected = driver.shared_reads.get((driver.shared_loop_scope, Kernel('shared_read', node).digest))
    demand = driver.floating_layouts.get(node)
    if selected is None or demand is None:
        return None
    if demand.captures and any(policy.vectorize is False for policy in driver.region_policies.values()):
        raise ValueError('shared floating captures require vectorized regions')
    if demand.axis != selected.layout.axis or demand.value.shape != selected.value.shape:
        raise ValueError('shared floating layout changed')
    selected.bytes = (4 * math.prod(node.shape) + 63) // 64 * 64
    slot = driver.reserve_workspace(selected.bytes * driver.read_count(selected), pinned=True)
    loop_inputs = {n.attr('name'): n for n in Kernel('read_domain', node).inputs}
    iteration = driver.region_values.get(loop_inputs.get('iteration'))
    if selected.iteration and iteration is None:
        raise ValueError('missing floating preparation iteration')
    driver.shared_slots[slot] = selected, iteration
    body = []
    driver.expression(node.args[0], (), body, {})
    driver.region_values[node] = driver.const(body, 0, 'i32')
    driver.shared_cost_sites[driver.region_values[node].name] = selected
    layout = (slot, demand.axis, selected.float_panel_width) if selected.float_panel_width else (slot, demand.axis)
    for operand in demand.operands:
        driver.shared_floating[operand] = layout
    driver.floating_capture_paths.extend((path, operand, layout)
                                         for path, operand in demand.captures)
    return body


def producer(record, schedule, target):
    value = record.value.T if record.layout.axis == 0 else record.value
    graph = Kernel('shared_float_prepare', value)
    unused = input_tensor('_aks_unused_operand', (16, value.shape[0]))
    lowerer = RegionSMELowerer(Kernel('shared_prepare', unused @ value),
                               replace(schedule, bf16_mode='strict'), target)
    lowerer.packing_read = next(n for n in graph.nodes if n.op == 'memory_read')
    slot = lowerer.reserve_workspace(record.bytes)
    body = [I('workspace_begin', attrs={'buffer': slot})]
    row, column = lowerer.value('i64'), lowerer.value('i64')
    outer, inner = [], []
    first = lowerer.binary(inner, 'mul', column, lowerer.const(inner, lowerer.lanes))
    pg = lowerer.emit(inner, 'arm_predicate', 'vpred', lowerer.binary(inner, 'sub',
        lowerer.const(inner, value.shape[1]), first))
    result = lowerer.vector_expression(value, (row, first), 1, pg, inner, {})
    if record.float_panel_width:
        from .fp32_panel_reads import panel_offset
        offset = panel_offset(lowerer, inner, lowerer.const(inner, 0), value.shape[0],
                              record.float_panel_width, row, first)
    else:
        offset = lowerer.binary(inner, 'add', lowerer.binary(inner, 'mul', row,
            lowerer.const(inner, value.shape[1])), first)
    offset = lowerer.binary(inner, 'add', lowerer.workspace_base(inner, slot, unit=4), offset)
    inner.append(I('arm_workspace_store', args=(pg, offset, result)))
    outer.append(I('for', attrs={'iv': column, 'extent': (value.shape[1]+lowerer.lanes-1)//lowerer.lanes}, body=inner))
    body.append(I('for', attrs={'iv': row, 'extent': value.shape[0]}, body=outer))
    from .sve_reference import _version_operands
    result = lowerer.make_program(_version_operands(lowerer, body))
    if result.workspace_bytes != record.bytes:
        raise ValueError('shared floating producer layout differs')
    return replace(result, schedule=schedule, sve_bits=target.sve_bits)
