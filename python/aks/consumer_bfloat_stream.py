"""Consume a closed FP32 map in its sum and ordered BF16 matrix product."""
from .lowering import Instruction as I


def map_exp(driver, producer):
    if producer is None or producer.op == 'exp':
        return producer
    if producer.op != 'select':
        return None
    mask, value, fallback = producer.args
    def unwrap(node):
        while node.op == 'after' and driver.completed_capture_effect(node.args[0]):
            node = node.args[1]
        return node
    mask, value, fallback = (unwrap(n) for n in (mask, value, fallback))
    def private_index(node):
        node = unwrap(node)
        if node in driver.materialized:
            return node not in driver.filling_materialized
        if node in driver.region_values or node.op in {'constant', 'arange'}:
            return True
        if node.op == 'axis_extent':
            return type(node.args[0].shape[node.attr('axis')]) is int
        if node.op in {'lt', 'le', 'ge', 'gt', 'add', 'sub', 'mul', 'reshape', 'transpose',
                       'broadcast_to', 'logical_and', 'logical_or'}:
            return all(private_index(arg) for arg in node.args)
        return False
    if (value.op == 'exp' and value.shape == producer.shape and fallback.op == 'constant'
            and fallback.attr('value') == 0 and mask.shape in ((producer.shape[0], 1), producer.shape)
            and private_index(mask)):
        if mask.shape != (producer.shape[0], 1):
            if not getattr(driver, 'elementwise_map_masks', True):
                return None
            from .lowering_decisions import record
            record(driver, 'elementwise_map_mask', producer)
        return value
    return None


def lower(driver, group, producer, plans):
    from .consumer_reduction import _materialized, column_operand_use
    exp = map_exp(driver, producer)
    approximate = exp is not None and dict(exp.attrs).get('approximation') is not None
    if (not (approximate or getattr(driver, 'streamed_bfloat_enabled', False)) or len(group) != 1
            or group[0].op != 'sum' or len(plans) != 1 or exp is None
            or (producer is not exp and not approximate)
            or 'sme-fa64' not in driver.target.features
            or driver.target.sve_bits != driver.target.sme_bits
            or driver.row_epilogue is not None):
        return None
    operand, child, axis, _ = plans[0]
    users = tuple(driver.packing_consumers.get(operand, ()))
    if (axis != 0 or operand.dtype.value != 'bf16'
            or not column_operand_use(operand, producer, axis)
            or len(users) != 1 or users[0].op != 'matmul'
            or child.schedule.packed_layout != 'panel-major'
            or getattr(child, 'grouped', False) or getattr(child, 'panel_width', 0)):
        return None
    product, = users
    length, width = producer.shape

    def ready(node):
        if node in driver.packed_read_operands:
            return True
        if node in driver.materialized:
            return node not in driver.filling_materialized
        if node.op in {'transpose', 'cast'}:
            return ready(node.args[0])
        if node.op == 'reshape' and tuple(s for s in node.shape if s != 1) == tuple(
                s for s in node.args[0].shape if s != 1):
            return ready(node.args[0])
        return (node.op == 'after' and driver.completed_capture_effect(node.args[0])
                and ready(node.args[1]))

    bank_columns = 4 * driver.lanes
    wide = approximate and product.shape[1] > bank_columns and product.shape[1] % bank_columns == 0
    if (product.args[0] is not operand or (product.shape[1] != bank_columns and not wide)
            or width % driver.lanes or length % 2 or not ready(product.args[1])):
        return None
    if approximate:
        # This explicit operation contract assumes default floating controls
        # and does not preserve exception status. No strict-mode branch or
        # materialized probability plane is needed.
        reduction = group[0]
        driver.reserve_materialized(reduction)
        driver.reductions[reduction] = driver.materialized[reduction][0] // 4
        driver.reserve_materialized(product)
        previous_operand = driver.packed_read_operands.get(operand)
        driver.packed_read_operands[operand] = driver.reserve_workspace(child.a_bytes)
        previous = getattr(driver, 'streamed_bfloat_current', None)
        driver.streamed_bfloat_current = (product, producer, reduction)
        try:
            from .mapped_matrix_epilogue import lower as export
            body = export(driver, product)
            if body is None:
                body = driver.materialize_matrix(product)
        finally:
            driver.streamed_bfloat_current = previous
            if previous_operand is None:
                driver.packed_read_operands.pop(operand, None)
            else:
                driver.packed_read_operands[operand] = previous_operand
        driver.streamed_matrix_products.add(product)
        return [driver.workspace_begin(reduction), *body]
    # Preserve the original path for callers whose FPCR would change at the
    # BFMOPA boundary. Map/sum arithmetic must still see the caller's FPCR.
    ordinary = _materialized(driver, group, producer, plans)
    driver.reserve_materialized(product)
    ordinary += driver.materialize_matrix(product)
    current = getattr(driver, 'streamed_bfloat_current', None)
    driver.streamed_bfloat_current = (product, producer, group[0])
    try:
        fused = driver.materialize_matrix(product)
    finally:
        driver.streamed_bfloat_current = current
    driver.streamed_matrix_products.add(product)
    body = []
    guard = driver.emit(body, 'arm_column_export_guard', 'bool')
    fallback = driver.emit(body, 'logical_not', 'bool', guard)
    return [*body, I('if', args=(guard,), attrs={'bf16_mapped_consumer': True},
                    body=[driver.workspace_begin(group[0]), *fused]),
            I('if', args=(fallback,), body=ordinary)]
