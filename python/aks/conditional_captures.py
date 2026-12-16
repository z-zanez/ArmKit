"""Vectorize branch-local tensor copies without removing scalar conversions."""
import math


def lower(driver, source, destination):
    result = _lower(driver, source, destination)
    remember_conversion(driver, source, destination)
    from .predicate_bounds import alias
    alias(driver, source, destination)
    return result


def remember_conversion(driver, source, destination):
    if (destination.op != 'input' or not destination.attr('name').startswith('capture_')
            or destination.dtype.value not in {'f16', 'bf16'}
            or driver.materialized[destination][1] != 'f32'):
        return
    value = source
    while value not in driver.materialized:
        if value.op == 'reshape':
            value = value.args[0]
        elif value.op == 'after' and driver.completed_capture_effect(value.args[0]):
            value = value.args[1]
        else:
            return
    if value.dtype != destination.dtype:
        return
    # This freshly copied capture is read-only. Both copy paths reapply the
    # private source's logical half conversion before widening its storage.
    # Repeated conversions of that result are idempotent, including NaNs.
    if not hasattr(driver, '_canonical_capture_storage'):
        driver._canonical_capture_storage = {}
    driver._canonical_capture_storage[driver.materialized[destination]] = destination.dtype


def _lower(driver, source, destination):
    from .lowering import Lowerer

    def scalar():
        return Lowerer.copy_to_materialized(driver, source, destination)

    if not driver.region_vectorize or math.prod(destination.shape) <= 1:
        return scalar()
    pending, seen = [source], set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if len(seen) > 256:
            return scalar()
        if node not in driver.materialized and node not in driver.region_values:
            pending.extend(node.args)
    # Emit at the existing capture position inside the selected branch. Scalar
    # controls keep their preceding path; private half loads retain conversion.
    previous = getattr(driver, 'direct_read_views', None)
    previous_conversion = getattr(driver, '_conditional_capture_conversion', False)
    driver.direct_read_views = set(previous or ()) | seen
    driver._conditional_capture_conversion = True
    try:
        # A conditional input must never register an entry-time packing pass:
        # even strided caller views are read only by this branch's predicates.
        return driver.copy_to_materialized(source, destination)
    finally:
        driver._conditional_capture_conversion = previous_conversion
        if previous is None:
            del driver.direct_read_views
        else:
            driver.direct_read_views = previous


def convert_private_load(driver, node, predicate, value, body):
    # Match scalar materialized_load: a private half snapshot is converted back
    # to its logical type even when its physical storage is widened FP32. This
    # preserves BF16 signaling-NaN quieting without scalarizing the whole copy.
    if (getattr(driver, '_conditional_capture_conversion', False)
            and node.dtype.value in {'f16', 'bf16'}):
        op = 'arm_half_round' if node.dtype.value == 'f16' else 'arm_bfloat_round'
        return driver.emit(body, op, 'vf32', predicate, value)
    return value
