"""Store closed FP32 snapshots in their matrix consumers' column panels."""
from .packed_reads import read_layouts


def plan(nodes, outputs, tile):
    nodes = tuple(nodes)
    bm, bn, bk = tile
    result = {}
    for read, choice in read_layouts(nodes, outputs, dtypes={'f32'}).items():
        if (choice.axis != 1 or len(read.shape) < 2
                or any(s != 1 for s in read.shape[:-2])
                or read.shape[-1] <= bn
                or read.shape[-2] < 2 * bk):
            continue
        # Unit reshapes preserve the original row/vector read order. Transposes
        # require a different load traversal and retain their existing lowering.
        value, count = choice.value, 0
        while value.op == 'reshape' and count < 128:
            value, count = value.args[0], count + 1
        if value is not read:
            continue
        users = [node for node in nodes if node.op in {'matmul', 'batched_matmul'}
                 and node.args[1] in choice.operands]
        if users and all(node.shape[-2] >= bm for node in users):
            result[read] = choice.operands
    return result


def panel_offset(lowerer, body, base, k, width, row, column, *, columns=None):
    panel = lowerer.emit(body, 'idiv', 'i64', column, lowerer.const(body, width))
    within = lowerer.emit(body, 'rem', 'i64', column, lowerer.const(body, width))
    if columns is not None and columns % width:
        # The last panel stores only its valid columns. Both producer and
        # consumer already mask vectors at the logical column boundary.
        tail = lowerer.emit(body, 'eq', 'bool', panel,
                            lowerer.const(body, columns // width))
        stride = lowerer.emit(body, 'select', 'i64', tail,
                              lowerer.const(body, columns % width), lowerer.const(body, width))
        first = lowerer.binary(body, 'mul', panel, lowerer.const(body, k * width))
        offset = lowerer.binary(body, 'add', first,
            lowerer.binary(body, 'add', lowerer.binary(body, 'mul', row, stride), within))
    else:
        offset = lowerer.binary(body, 'add', lowerer.binary(body, 'mul',
            lowerer.binary(body, 'add', lowerer.binary(body, 'mul', panel,
                           lowerer.const(body, k)), row), lowerer.const(body, width)), within)
    return lowerer.binary(body, 'add', base, offset)


def snapshot_offset(driver, read, coordinates, body):
    consumers = getattr(driver, 'fp32_panel_choices', {}).get(read)
    if (not consumers or driver.target.sve_bits != driver.target.sme_bits
            or driver.resident_matrices):
        return None
    slot, storage = driver.materialized[read]
    if storage != 'f32':
        return None
    width = getattr(driver, 'block_panel_widths', {}).get(read, driver.matrix_schedule.tile[1])
    for operand in consumers:
        driver.fp32_panel_operands[operand] = slot, width
    base = driver.workspace_base(body, slot, unit=4)
    return panel_offset(driver, body, base, read.shape[-2], width, *coordinates[-2:],
                        columns=read.shape[-1])


def load(child, node, indices, axis, predicate, body):
    width = getattr(child, 'fp32_panel_width', None)
    if width is None or axis != 1 or node is not child.dot.args[1]:
        return None
    base = child.emit(body, 'idiv', 'i64', child.operand_bases[1], child.const(body, 4))
    offset = panel_offset(child, body, base, node.shape[0], width, *indices,
                          columns=node.shape[1])
    return child.emit(body, 'arm_workspace_load', 'vf32', predicate, offset, splat=False)
