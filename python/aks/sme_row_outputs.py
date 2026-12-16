"""Share completed SME row consumers without increasing estimated SSA pressure."""

from .register_pressure import structured_simd_liveness
from .sve_row_cache import expression_nodes


def compatible(consumer, pair):
    # Row reductions and public output order stay fixed. Do not merge scans
    # across reused cache slots: their original full-scan lifetimes may overlap.
    slots = [slot[0] for slot in consumer.cache.slots.values()]
    if len(set(slots)) != len(slots):
        return False
    left, right = (output for _, output in pair)
    if left.shape != consumer.product.shape or right.shape != left.shape:
        return False
    shared = expression_nodes((left,)) & expression_nodes((right,))
    return any(node.op != 'constant' for node in shared)


def pressure_safe(separate, fused, *, live_out):
    old = structured_simd_liveness(separate, live_out=live_out)
    new = structured_simd_liveness(fused, live_out=live_out)
    return (old is not None and new is not None
            and new['simd_values'] <= old['simd_values']
            and new['predicate_values'] <= old['predicate_values'])


def output_scans(consumer, row, *, enabled=True):
    outputs = tuple(enumerate(consumer.kernel.outputs))
    body, index = [], 0
    while index < len(outputs):
        pair = outputs[index:index+2]
        if not enabled or len(pair) != 2 or not compatible(consumer, pair):
            body.extend(consumer.output_scan(row, pair[:1]))
            index += 1
            continue
        before = {node: slot[1] for node, slot in consumer.cache.slots.items()}
        separate = [ins for output in pair for ins in consumer.output_scan(row, (output,))]
        after = {node: slot[1] for node, slot in consumer.cache.slots.items()}
        counter = consumer.lowerer.counter
        for node, ready in before.items():
            consumer.cache.slots[node][1] = ready
        fused = consumer.output_scan(row, pair)
        # Keep every computed row statistic live through the candidate loop.
        # This is an IR comparison, not a claim about backend register spills.
        if pressure_safe(separate, fused, live_out=tuple(consumer.region_values.values())):
            body.extend(fused)
        else:
            body.extend(separate)
            consumer.lowerer.counter = counter
        for node, ready in after.items():
            consumer.cache.slots[node][1] = ready
        index += 2
    return body
