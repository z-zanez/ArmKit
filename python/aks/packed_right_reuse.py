"""Retain one compatible packed right layout across adjacent matrix consumers."""
def value_key(driver, operand):
    while operand.op == 'after' and driver.completed_capture_effect(operand.args[0]):
        operand = operand.args[1]
    return operand


def advance(driver, product):
    cache = driver.retained_packed_right
    right = value_key(driver, product.args[1])
    if (product.shape[:-2] or product.args[0].dtype.value == 'f32'
            or any(key[0] is not right for key in cache)):
        cache.clear()


def select(driver, product, child):
    cache = driver.retained_packed_right
    right = product.args[1]
    if (product.shape[:-2] or child.panel_width or child.schedule.direct_rhs
            or right in driver.packed_read_operands or right in driver.packing_once
            or driver.block_plan is not None and driver.block_plan.policy.reuse == 'none'):
        cache.clear()
        return None, {}
    key = (value_key(driver, right), 1, child.lanes, child.groups, child.group_width,
           child.schedule.packed_layout, child.schedule.tile[1], child.schedule.cache_block)
    if key not in cache:
        cache.clear()
    return key, cache
