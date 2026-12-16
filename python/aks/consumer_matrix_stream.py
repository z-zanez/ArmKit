"""Consume a closed FP32 map in its sum and FP32 or BF16 matrix product."""
from dataclasses import replace
from itertools import zip_longest
import math

from .lowering import Instruction as I


def map_factor(bfloat, fused_export, length, *, table=False):
    # Bounded table maps fit ten independent chains without extending the
    # ordered sum or BFMOPA dependency chains. Other math keeps its old budget.
    if bfloat and table and length % 10 == 0:
        return 10
    return 4 if (fused_export or bfloat) and length % 4 == 0 else (2 if bfloat else 1)


def lower(driver, group, cached, *, once=()):
    from .consumer_fp32 import consumer_frontier, snapshot_base
    from .consumer_reduction import vertical_group
    from .private_matrix_view import plan as private_view
    from .lowering_decisions import record
    if not getattr(driver, 'streamed_fp32_enabled', False):
        return None
    def decline(reason, node=None):
        if group:
            record(driver, 'mapped_consumer', group[0] if node is None else node, reason)
        return None
    if not driver.region_vectorize or not vertical_group(group):
        return decline('requires-vectorized-column-reduction')
    if len(group) != 1 or group[0].op != 'sum' or group[0] in once:
        return decline('requires-one-current-sum')
    if 'sme-fa64' not in driver.target.features:
        return decline('requires-sme-fa64')
    if driver.target.sve_bits != driver.target.sme_bits:
        return decline('requires-equal-vector-lengths')
    producer = group[0].args[0]
    while producer.op == 'after' and driver.completed_capture_effect(producer.args[0]):
        producer = producer.args[1]
    from .consumer_bfloat_stream import map_exp
    exp = map_exp(driver, producer)
    new_map = False
    if exp is None and getattr(driver, 'early_fp32_columns', False):
        from .column_schedule import MAPS
        from .consumer_reduction import _ready_pointwise_map
        new_map = producer.op in MAPS and _ready_pointwise_map(driver, producer)
    if (exp is None and not new_map) or producer in driver.materialized or producer in once:
        return decline('requires-unmaterialized-exp')
    if exp is not None and producer is not exp and dict(exp.attrs).get('approximation') != 'nonpositive-linear':
        return decline('requires-explicit-masked-map-contract')
    # Earlier groups may already have prepared a transposed view even when
    # the producer itself has no slot. Do not recompute that value merely to
    # avoid a snapshot: retain the existing prepared-operand path instead.
    frontier=consumer_frontier(driver,group,producer,element_limit=None,
                               prepared=driver.materialized)
    if frontier is None: return decline('no-closed-consumer-frontier')
    products={use.product for use in frontier.matrix_uses}
    if len(products) != 1:
        return decline('requires-one-matrix-consumer')
    product, = products
    if not any(use.axis==0 for use in frontier.matrix_uses):
        return decline('requires-left-matrix-operand', product)
    if not 0 < product.shape[1] <= 4 * driver.lanes:
        return decline('consumer-width-exceeds-za-budget', product)
    if driver.row_epilogue is not None:
        return decline('row-epilogue-already-active', product)
    if (snapshot_base(driver, product.args[1], 1) is None
            and private_view(driver, product.args[1]) is None):
        return decline('rhs-view-not-ready', product)
    reduction = group[0]
    driver.reserve_materialized(reduction)
    driver.reductions[reduction] = driver.materialized[reduction][0] // 4
    driver.reserve_materialized(product)
    # The existing matrix operand planner needs an address placeholder; the
    # stream reads the expression directly, and liveness removes this slot.
    slot = driver.reserve_workspace(math.prod(producer.shape) * 4)
    driver.materialized[producer] = (slot, 'f32')
    previous = getattr(driver, 'streamed_fp32_current', None)
    driver.streamed_fp32_current = (product, producer, reduction)
    try:
        from .mapped_matrix_epilogue import lower as lower_export
        body = lower_export(driver, product)
        if body is None:
            body = driver.materialize_matrix(product)
    finally:
        driver.streamed_fp32_current = previous
        driver.materialized.pop(producer, None)
    driver.streamed_matrix_products.add(product)
    if new_map:
        record(driver, 'early_fp32_columns', producer)
    record(driver, 'mapped_consumer', product)
    return [driver.workspace_begin(reduction), *body]


def emit(driver, child, node):
    current = (getattr(driver, 'streamed_bfloat_current', None)
               or getattr(driver, 'streamed_fp32_current', None))
    if current is None or current[0] is not node:
        return None
    _, producer, reduction = current
    saved = driver.materialized.pop(producer, None)
    child.value = driver.value
    try:
        return _emit(driver, child, producer, reduction)
    finally:
        if saved is not None:
            driver.materialized[producer] = saved
        child.counter = driver.counter


def _emit(driver, child, producer, reduction):
    from .consumer_reduction import _invariant_cache
    from .vector_phases import walk, definitions, uses
    from .column_export import remap
    lanes = driver.lanes
    length, width = producer.shape
    outer, panel = [], driver.value('i64')
    col = driver.binary(outer, 'mul', panel, driver.const(outer, lanes))
    bfloat = child.dot.args[0].dtype.value == 'bf16'
    columns = child.dot.shape[1]
    banks = columns // (4 * lanes) if bfloat else 1
    replay = banks > 1
    tiles = 4 if replay else (columns + lanes - 1) // lanes
    full_geometry = width % lanes == 0 and (columns == 4 * lanes or replay)
    if replay:
        # One pair vector per reduction pair, reused by every remaining ZA bank.
        pair_slot = driver.reserve_workspace(length * lanes * 2)
        outer.append(I('workspace_begin', attrs={'buffer': pair_slot}))
        pair_base = driver.workspace_base(outer, pair_slot, unit=4)

    def pair_address(block, pair):
        return driver.binary(block, 'add', pair_base,
                             driver.binary(block, 'mul', pair, driver.const(block, lanes)))
    # The producer's columns become ZA rows. Its tail predicate must not mask
    # the independent RHS columns; the two outer-product axes need separate
    # predicates even though their vector lengths are equal.
    full_predicate = width % lanes == 0
    pg = (driver.emit(outer, 'arm_full_predicate', 'vpred') if full_predicate else
          driver.emit(outer, 'arm_predicate', 'vpred',
              driver.binary(outer, 'sub', driver.const(outer, width), col)))
    if full_geometry:
        right_predicates = (pg,) * 4
    else:
        right_predicates = tuple(driver.emit(outer, 'arm_predicate', 'vpred',
            driver.const(outer, min(lanes, columns - tile * lanes))) for tile in range(tiles))
    ph = driver.emit(outer, 'arm_predicate_halfs', 'vpred16', driver.const(outer, 2 * lanes)) if bfloat else None
    initial = driver.emit(outer, 'arm_splat', 'vf32', driver.const(outer, 0., 'f32'))
    invariant = _invariant_cache(driver, producer, col, pg, outer)
    from .approximate_exp import prepare_column, shifted_group, version_loop
    prepared = prepare_column(driver, producer, col, pg, outer, invariant)
    outer.append(I('arm_za_zero'))
    ki, acc, result = driver.value('i64'), driver.value('vf32'), driver.value('vf32')
    inner = []
    fused_export = getattr(driver, 'mapped_epilogue_active', False)
    factor = map_factor(bfloat, fused_export, length,
        table=driver.lanes == 16 and dict(producer.attrs).get('approximation') == 'nonpositive-table')
    if bfloat:
        from .consumer_bfloat_stream import map_exp
        source_exp = map_exp(driver, producer)
        # Selecting zero outside the valid region preserves the approximate
        # producer's conversion contract. Pack the already masked values.
        native_pair = (source_exp is not None and dict(source_exp.attrs).get('approximation') is not None
                       and 'sve-bf16' in driver.target.features)
        first = driver.binary(inner, 'mul', ki, driver.const(inner, factor))
        rows = [driver.binary(inner, 'add', first, driver.const(inner, offset)) for offset in range(factor)]
        # Addresses are independent of the map values. Establish them before
        # the exp branch so its bounded conversion/consumer pass sees only
        # the actual vector consumers, not repeated packed-layout arithmetic.
        offsets = []
        for index in range(0, factor, 2):
            pair = driver.emit(inner, 'idiv', 'i64', rows[index], driver.const(inner, 2))
            offsets.append([child.offset(inner, driver.const(inner, tile), pair,
                            driver.const(inner, 0), driver.const(inner, 0), child.b_base, local=True)
                            for tile in range(4)])
        zero = driver.emit(inner, 'arm_splat_i32', 'vi32', driver.const(inner, 0, 'i32'))
        shift = driver.emit(inner, 'arm_splat_i32', 'vi32', driver.const(inner, 16, 'i32'))
        anchor = driver.group_anchor(producer)
        coordinates = [(row, col) for row in rows]
        values = (shifted_group(driver, prepared, coordinates, pg, inner, invariant) if prepared is not None else
                  driver.group_expressions(producer, anchor, coordinates, 1, pg, inner, cache=invariant)
                  if anchor is not None else
                  [driver.vector_expression(producer, indices, 1, pg, inner, dict(invariant))
                   for indices in coordinates])
        updated = acc
        for value in values:
            updated = driver.emit(inner, 'arm_add', 'vf32', pg, updated, value)
        for index in range(0, factor, 2):
            if native_pair:
                bits = driver.emit(inner, 'arm_native_bfloat_pair', 'vi32', pg, *values[index:index + 2],
                                   full_predicate=full_predicate)
            else:
                words = []
                for value in values[index:index + 2]:
                    rounded = driver.emit(inner, 'arm_bfloat_round', 'vf32', pg, value)
                    raw = driver.emit(inner, 'arm_half_bits', 'vi32', pg, rounded, storage='bf16')
                    words.append(driver.emit(inner, 'arm_integer_select', 'vi32', pg, pg, raw, zero))
                high = driver.emit(inner, 'arm_integer_shift_left', 'vi32', pg, words[1], shift)
                bits = driver.emit(inner, 'arm_integer_bit_or', 'vi32', pg, words[0], high)
            packed = driver.emit(inner, 'arm_reinterpret_bf16', 'vbf16', bits)
            if replay:
                pair = driver.emit(inner, 'idiv', 'i64', rows[index], driver.const(inner, 2))
                inner.append(I('arm_workspace_store_i32', args=(pg, pair_address(inner, pair), bits)))
            for tile, offset in enumerate(offsets[index // 2]):
                right = driver.emit(inner, 'arm_load_bf16', 'vbf16', ph, offset)
                inner.append(I('arm_mopa_bf16', args=(ph, ph, packed, right), attrs={'tile': tile}))
    elif factor == 1:
        value = (shifted_group(driver, prepared, [(ki,col)], pg, inner, invariant)[0] if prepared is not None else
                 driver.vector_expression(producer, (ki, col), 1, pg, inner, dict(invariant)))
        updated = driver.emit(inner, 'arm_add', 'vf32', pg, acc, value)
        for tile, right_pg in enumerate(right_predicates):
            right = child.load_view(child.dot.args[1], (ki, driver.const(inner, tile * lanes)), 1, right_pg, inner)
            inner.append(I('arm_mopa', args=(pg, right_pg, value, right), attrs={'tile': tile}))
    else:
        index = driver.binary(inner, 'mul', ki, driver.const(inner, factor))
        chains, values, indices = [], [], []
        for offset in range(factor):
            step = driver.binary(inner, 'add', index, driver.const(inner, offset))
            chain = []
            if prepared is None:
                values.append(driver.vector_expression(producer, (step, col), 1, pg, chain, dict(invariant)))
            indices.append(step)
            chains.append(chain)
        inner.extend(ins for stage in zip_longest(*chains) for ins in stage if ins is not None)
        if prepared is not None:
            values = shifted_group(driver, prepared, [(step,col) for step in indices], pg, inner, invariant)
        updated = acc
        for step, value in zip(indices, values):
            updated = driver.emit(inner, 'arm_add', 'vf32', pg, updated, value)
            for tile, right_pg in enumerate(right_predicates):
                right = child.load_view(child.dot.args[1], (step, driver.const(inner, tile * lanes)), 1, right_pg, inner)
                inner.append(I('arm_mopa', args=(pg, right_pg, value, right), attrs={'tile': tile}))
    from .consumer_map_pipeline import lower as pipeline_map
    pipeline_options = {} if full_geometry else {'right_predicates': right_predicates}
    pipelined = pipeline_map(driver, child, producer, col, pg, invariant, initial, **pipeline_options)
    if pipelined is None:
        loop = I('reduce_group', args=(updated,), attrs={'iv': ki, 'extent': length // factor,
            'accs': (acc,), 'results': (result,), 'initials': (initial,), 'unroll': False}, body=inner)
        versioned = version_loop(driver, loop, prepared)
        if bfloat and prepared is not None:
            from .mapped_group_pipeline import lower as overlap_groups
            versioned = overlap_groups(driver, versioned)
        outer.append(versioned)
    else:
        mapped_body, result = pipelined
        outer.extend(mapped_body)
    total = driver.binary(outer, 'add', col,
        driver.workspace_base(outer, driver.materialized[reduction][0], unit=4))
    outer.append(I('arm_workspace_store', args=(pg, total, result)))
    valid, ri, export = driver.const(outer, True, 'bool'), driver.value('i64'), []
    row = driver.binary(export, 'add', ri, col)
    child.output_row(export, row, ri,
        [(tile, driver.const(export, tile * lanes), valid, right_pg)
         for tile, right_pg in enumerate(right_predicates)])
    row_count = lanes
    if width % lanes:
        remaining = driver.binary(outer, 'sub', driver.const(outer, width), col)
        short = driver.binary(outer, 'lt', remaining, driver.const(outer, lanes), 'bool')
        row_count = driver.emit(outer, 'select', 'i64', short, remaining, driver.const(outer, lanes))
    outer.append(I('for', attrs={'iv': ri, 'extent': row_count}, body=export))
    if replay:
        bank, pair = driver.value('i64'), driver.value('i64')
        bank_body, dot = [I('arm_za_zero')], []
        following = driver.binary(bank_body, 'add', bank, driver.const(bank_body, 1))
        first_tile = driver.binary(bank_body, 'mul', following, driver.const(bank_body, 4))
        bits = driver.emit(dot, 'arm_workspace_load_i32', 'vi32', pg, pair_address(dot, pair), splat=False)
        left = driver.emit(dot, 'arm_reinterpret_bf16', 'vbf16', bits)
        output_columns = []
        for tile in range(4):
            index = driver.binary(bank_body, 'add', first_tile, driver.const(bank_body, tile))
            output_columns.append(driver.binary(bank_body, 'mul', index, driver.const(bank_body, lanes)))
            address = child.offset(dot, index, pair, driver.const(dot, 0), driver.const(dot, 0),
                                   child.b_base, local=True)
            right = driver.emit(dot, 'arm_load_bf16', 'vbf16', ph, address)
            dot.append(I('arm_mopa_bf16', args=(ph, ph, left, right), attrs={'tile': tile}))
        bank_body.append(I('for', attrs={'iv': pair, 'extent': length // 2}, body=dot))
        row_iv, write = driver.value('i64'), []
        row = driver.binary(write, 'add', row_iv, col)
        child.output_row(write, row, row_iv, [(i, start, valid, pg) for i, start in enumerate(output_columns)])
        bank_body.append(I('for', attrs={'iv': row_iv, 'extent': row_count}, body=write))
        outer.append(I('for', attrs={'iv': bank, 'extent': banks - 1}, body=bank_body))
    body = [I('for', attrs={'iv': panel, 'extent': (width+lanes-1)//lanes}, body=outer)]
    if bfloat:
        from .branch_consumers import lower_exp_consumers
        from .native_bfloat import pack_exp_consumers
        body = pack_exp_consumers(driver, lower_exp_consumers(driver, body))
    body = child.make_program(body)
    declared = {v for ins in walk(body) for v in definitions(ins)}
    captures = tuple(dict.fromkeys(v for ins in walk(body) for v in uses(ins) if v not in declared))
    if any(v.dtype not in {'i64', 'bool', 'i32'} for v in captures):
        raise ValueError('mapped matrix stream has unresolved vector captures')
    if any('input' in ins.attrs or ins.op.startswith('reference_') for ins in walk(body)):
        raise ValueError('mapped matrix stream has unresolved public accesses')
    if getattr(child, 'region_za_packing', ([], ()))[0]:
        raise ValueError('mapped matrix stream requires closed workspace operands')
    prefix, restore, arguments, mapping = [], [], [], {}
    for capture in captures:
        if capture.dtype in {'bool', 'i32'}:
            argument = driver.emit(prefix, 'cast', 'i64', capture)
            mapping[capture] = driver.emit(restore, 'cast', capture.dtype, argument)
            arguments.append(argument)
        else:
            arguments.append(capture)
    def rename(items):
        result = []
        for ins in items:
            attrs = remap(ins.attrs, mapping)
            if ins.op in {'arm_fma', 'arm_fexpa', 'arm_floor', 'arm_ceil', 'arm_trunc', 'arm_round_even'}:
                attrs = {**attrs, 'streaming': True}
            result.append(replace(ins, result=remap(ins.result, mapping), args=remap(ins.args, mapping),
                attrs=attrs, body=rename(ins.body)))
        return result
    attrs = {'mapped_consumer': True}
    if bfloat:
        attrs.update(bf16_mode='sme-standard', bf16_mapped_consumer=True)
    if fused_export:
        attrs['mapped_epilogue'] = True
    return [*prefix, I('arm_stream', args=tuple(arguments), attrs=attrs, body=[*restore, *rename(body)])]
