"""Software pipeline for a closed FP32 map and matrix consumer."""
from itertools import zip_longest

from .lowering import Instruction as I


def lower(driver, child, producer, col, pg, invariant, initial, *, enabled=None, factor=None,
          right_predicates=None):
    if enabled is None:
        enabled = getattr(driver, 'fp32_map_pipeline_enabled', False)
    if factor is None:
        from .fp32_stream_policy import map_factor
        factor = map_factor(producer.shape[1], driver.lanes)
    length, _ = producer.shape
    from .consumer_bfloat_stream import map_exp
    exp = map_exp(driver, producer)
    if (not enabled or factor not in (2,4,8) or driver.lanes != 16 or length < 2*factor or length % factor
            or child.dot.args[0].dtype.value != 'f32'
            or not getattr(driver, 'mapped_epilogue_active', False)
            or exp is None or dict(exp.attrs).get('approximation') != 'nonpositive-linear'):
        return None
    right_predicates = (pg,) * 4 if right_predicates is None else right_predicates

    def maps(body, first):
        rows = [driver.binary(body, 'add', first, driver.const(body, n)) for n in range(factor)]
        chains, values = [], []
        for row in rows:
            chain = []
            values.append(driver.vector_expression(producer, (row, col), 1, pg, chain, dict(invariant)))
            chains.append(chain)
        body.extend(ins for stage in zip_longest(*chains) for ins in stage if ins is not None)
        return values

    def consume(body, first, values, acc):
        for n, value in enumerate(values):
            row = driver.binary(body, 'add', first, driver.const(body, n))
            acc = driver.emit(body, 'arm_add', 'vf32', pg, acc, value)
            for tile, right_pg in enumerate(right_predicates):
                rhs = child.load_view(child.dot.args[1],
                    (row, driver.const(body, tile * driver.lanes)), 1, right_pg, body)
                body.append(I('arm_mopa', args=(pg, right_pg, value, rhs), attrs={'tile': tile}))
        return acc

    body = []
    values = maps(body, driver.const(body, 0))
    iv = driver.value('i64')
    accs = tuple(driver.value('vf32') for _ in range(len(values)+1))
    results = tuple(driver.value('vf32') for _ in range(len(values)+1))
    inner, mapping, consuming = [], [], []
    first = driver.binary(inner, 'mul', iv, driver.const(inner, factor))
    next_first = driver.binary(inner, 'add', first, driver.const(inner, factor))
    following = maps(mapping, next_first)
    updated = consume(consuming, first, accs[1:factor+1], accs[0])
    # Preserve each chain's dependencies and the ordered sum/FMOPA sequence.
    inner.extend(ins for stage in zip_longest(mapping, consuming) for ins in stage if ins is not None)
    body.append(I('reduce_group', args=(updated, *following), attrs={
        'iv': iv, 'extent': length // factor - 1, 'accs': accs, 'results': results,
        'initials': (initial, *values), 'unroll': False,
        'fp32_map_pipeline': factor}, body=inner))
    result = consume(body, driver.const(body, length - factor), results[1:factor+1], results[0])
    return body, result
