"""Evaluate total scalar integer expressions before broadcasting to SVE lanes.

This candidate does not move expressions across a control-flow boundary or
reassociate arithmetic. It uses the scalar language lowering, including its
defined division-by-zero, signed-overflow and narrow-integer rules.
"""
from .integer import INTEGER_OPS
from contextlib import contextmanager
from contextvars import ContextVar


_enabled = ContextVar('aks_uniform_integer', default=False)
_selection = ContextVar('aks_uniform_integer_selection', default=None)


@contextmanager
def preparation_scope(allowed=None):
    """Collect semantic origins; an optional whitelist bounds a second plan."""
    origins = {}
    selection = _selection.set((allowed, origins))
    token = _enabled.set(True)
    try:
        yield origins
    finally:
        _enabled.reset(token)
        _selection.reset(selection)


_TYPES = frozenset(('i8', 'u8', 'i32', 'bool'))
_OPS = INTEGER_OPS | frozenset(('add', 'sub', 'mul', 'cast', 'select',
    'lt', 'le', 'gt', 'ge', 'eq', 'ne', 'logical_and', 'logical_or',
    'logical_xor', 'logical_not'))


def standalone(driver):
    """Qualified pure integer pointwise programs do not cross SME boundaries."""
    selected = getattr(driver, '_uniform_integer_pointwise', None)
    if selected is None:
        selected = (driver.schedule.matrix_engine == 'sve'
                    and all(n.dtype.value in _TYPES and n.op in _OPS | {'input','constant'}
                            for n in driver.kernel.semantic_nodes))
        driver._uniform_integer_pointwise = selected
    return selected


def origin(driver, node):
    """Use semantic graph positions, not identities recreated by normalization."""
    cache = getattr(driver, '_uniform_integer_origins', None)
    if cache is None:
        cache = driver._uniform_integer_origins = {}
    active = getattr(driver, 'active_block_region', None)
    region = active.region if active is not None else None
    cache_key = id(region) if region is not None else None
    cached = cache.get(cache_key)
    if cached is None:
        if region is None:
            digest = driver.kernel.digest
            nodes = driver.kernel.semantic_nodes
        else:
            from .ir import Kernel
            digest = Kernel('uniform_region_origin',tuple(region.values[i].node for i in region.outputs)).digest
            nodes = tuple(value.node for value in region.values)
        keys = {value: (digest, index) for index, value in enumerate(nodes)}
        # Retain the region so its object ID cannot be recycled during lowering.
        cache[cache_key] = (region, keys)
    else:
        _, keys = cached
    return keys.get(node)


def lower(driver, node, body, *, enabled=None):
    enabled = (_enabled.get() or standalone(driver)) if enabled is None else enabled
    if not enabled or node.shape or node.dtype.value not in {'i8', 'u8', 'i32'} or node.op not in _OPS:
        return None
    selection = _selection.get()
    key = origin(driver, node) if selection is not None else None
    if selection is not None and selection[0] is not None and key not in selection[0]:
        return None
    if node in driver.materialized or node in driver.region_values:
        return None
    seen, pending = set(), [node]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if len(seen) > 64 or current.shape or current.dtype.value not in _TYPES:
            return None
        if current in getattr(driver, 'filling_materialized', ()):
            return None
        if current.op == 'constant':
            continue
        if current.op == 'input':
            # A loop value is already bound, or the input is an initialized
            # private capture / ordinary scalar argument. No reference read,
            # dynamic indexing or producer evaluation is introduced here.
            if (current in driver.region_values or current in driver.materialized
                    or current in driver.inputs):
                continue
            return None
        if current in driver.materialized or current in driver.region_values:
            return None
        if current.op not in _OPS or dict(current.attrs).get('saturate', False):
            return None
        pending.extend(current.args)
    value = driver.expression(node, (), body, {})
    value = driver.cast(body, value, 'i32')
    result = driver.emit(body, 'arm_splat_i32', 'vi32', value, uniform_integer=True)
    if selection is not None and key is not None:
        selection[1][result] = key
    return result
