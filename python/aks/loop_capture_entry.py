"""Experimental demand guard for pure tensor snapshots at counted-loop entry."""
import math
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib

_selection = ContextVar('aks_capture_entry_selection', default=None)


@contextmanager
def preparation_scope(allowed=None):
    token = _selection.set(allowed if allowed is not None else True)
    try:
        yield
    finally:
        _selection.reset(token)


def origin(node):
    selection = _selection.get()
    if selection is None:
        return None
    # Equivalent region bodies share a conservative selection class. If one
    # occurrence cannot retain its lifetime, all occurrences of that class
    # are excluded from the restricted rebuild.
    key = hashlib.sha256(node.attr('body').encode()).hexdigest()
    return key if selection is True or key in selection else None


def lower(driver, source, destination, bound, *, enabled=None, origin=None):
    from .lowering import Instruction
    if enabled is None:
        enabled = origin is not None and _selection.get() is not None
    if not enabled or not driver.region_vectorize or math.prod(source.shape) <= 1:
        return driver.copy_to_materialized(source, destination)
    # Do not suppress evaluated expressions, checked reads, effect tokens or
    # private half-format conversions. Only public immutable tensor views can
    # postpone their copy until the counted region is actually entered.
    value = source
    while value.op in {'reshape', 'transpose', 'broadcast_to', 'slice'}:
        if value in driver.materialized or len(value.args) != 1:
            return driver.copy_to_materialized(source, destination)
        value = value.args[0]
    if value.op not in {'input', 'constant'} or value in driver.materialized:
        return driver.copy_to_materialized(source, destination)
    body = []
    zero = driver.const(body, 0, 'i64')
    active = driver.emit(body, 'gt', 'bool', bound, zero)
    # This existing branch-local copy path keeps strided input preparation in
    # the branch instead of registering an unconditional entry packing stage.
    from .conditional_captures import lower as copy
    nested = copy(driver, source, destination)
    attrs = {'lazy_loop_capture': True}
    if origin is not None:
        attrs['capture_entry_origin'] = origin
    body.append(Instruction('if', args=(active,), attrs=attrs, body=nested))
    return body
