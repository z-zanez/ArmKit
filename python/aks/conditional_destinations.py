"""Forward branch results into distinct private consumer destinations."""
import math

from .control_flow import conditional_key


def lower(driver, node, destinations):
    previous = getattr(driver, '_conditional_destinations', None)
    driver._conditional_destinations = dict(destinations)
    try:
        return driver.lower_conditional(node)
    finally:
        driver._conditional_destinations = previous


def resolve(driver, node, *, enabled=True):
    """Prove that early branch writes cannot overwrite a captured value.

    Only exact typed private storage is forwarded. Rotating buffers must be a
    reciprocal pair under the same phase; widened half/scalar storage falls back.
    """
    if not enabled or not driver.schedule.workspace_reuse:
        return {}
    destinations = getattr(driver, '_conditional_destinations', None)
    if not destinations:
        return {}
    key = conditional_key(node)
    occupied, pending, seen = set(), list(node.args), set()
    while pending:
        source = pending.pop()
        if source in seen:
            continue
        seen.add(source)
        if source in driver.materialized:
            occupied.add(driver.materialized[source][0])
        else:
            pending.extend(source.args)
    targets, bases = {}, set()
    for output, destination in destinations.items():
        if output.op != 'conditional_result' or conditional_key(output) != key:
            continue
        storage = driver.materialized.get(destination)
        if (output.type != destination.type or math.prod(output.shape) <= 1
                or storage is None or storage[1] != output.dtype.value or storage[0] in occupied):
            continue
        rotation = driver.workspace_rotations.get(storage[0])
        if rotation is not None:
            partner, phase = rotation
            if partner == storage[0] or driver.workspace_rotations.get(partner) != (storage[0], phase):
                continue
        if storage[0] in bases:
            return {}
        bases.add(storage[0])
        targets[output.attr('output_index')] = destination
    return targets


def completed_copy(driver, source, destination):
    """A fully lowered conditional already occupies this exact destination."""
    if source.op != 'conditional_result' or source.type != destination.type:
        return False
    key = conditional_key(source)
    if key not in driver.conditional_states:
        return False
    slot = driver.conditional_states[key][source.attr('output_index')]
    storage = driver.materialized.get(slot)
    return (storage is not None and storage == driver.materialized.get(destination)
            and storage[1] == source.dtype.value)
