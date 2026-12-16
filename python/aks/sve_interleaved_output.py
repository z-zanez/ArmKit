"""Vectorize a periodic selection of two repeated fields across output records."""

from .lowering import Instruction
from .indexing import index_map


def fields(output):
    node = output
    while node.op == 'reshape':
        node = node.args[0]
    if node.op != 'select' or len(node.shape) != 1 or node.dtype.value not in {'i32', 'f32'}:
        return None
    condition, yes, no = node.args
    if condition.op not in {'eq', 'ne'}:
        return None
    modulo, parity = condition.args
    if modulo.op == 'constant':
        modulo, parity = parity, modulo
    if (modulo.op != 'modulo' or parity.op != 'constant' or parity.shape
            or parity.attr('value') not in (0, 1)):
        return None
    index, divisor = modulo.args
    if (index.op != 'arange' or index.shape != node.shape or index.attr('start') != 0
            or index.attr('step') != 1 or divisor.op != 'constant' or divisor.shape
            or divisor.attr('value') != 2):
        return None
    ordered = (no, yes) if (parity.attr('value') == 1) != (condition.op == 'ne') else (yes, no)
    pair = []
    for branch in ordered:
        if branch.op != 'reshape' or branch.shape != node.shape:
            from .periodic_fields import project
            return project(ordered, node.shape[0])
        repeated = branch.args[0]
        if repeated.op != 'broadcast_to' or len(repeated.shape) != 2 or repeated.shape[1] != 2:
            return None
        view = repeated.args[0]
        if view.shape != (repeated.shape[0], 1):
            return None
        source = view.args[0] if view.op == 'reshape' and view.args[0].shape == (view.shape[0],) else view
        pair.append(source)
    return tuple(pair)


def lower(driver, output, output_id):
    if (driver.schedule.output_layout != 'contiguous' or len(driver.kernel.outputs) != 1
            or output is not driver.kernel.outputs[output_id]):
        return None
    pair = fields(output)
    if pair is None:
        return None
    count, lanes = pair[0].shape[0], driver.lanes
    if type(count) is not int or count < lanes:
        return None
    pure = {'input', 'constant', 'arange', 'reshape', 'broadcast_to', 'transpose', 'index',
            'add', 'sub', 'mul', 'cast', 'select', 'eq', 'ne', 'modulo', 'bit_and',
            'take', 'floor_div', 'lt', 'le', 'gt', 'ge'}
    if any(n.op not in pure for n in driver.kernel.nodes):
        return None
    from .ir import Kernel
    from math import prod
    field_nodes = Kernel('fields', pair).nodes
    previous = getattr(driver, 'direct_read_views', ())
    driver.direct_read_views = set(previous or ()).union(
        n for n in field_nodes if n.op in {'input', 'index', 'transpose'})
    try:
        body = _groups(driver, output_id, pair, count, lanes, field_nodes)
        if prod(output.shape) % 2:
            last = driver.const(body, 2 * count)
            value = driver.expression(output, driver.unravel(output.shape, last, body), body, {})
            body.append(Instruction('store', args=(last, value), attrs={'output': output_id}))
        return body
    finally:
        driver.direct_read_views = previous


def _groups(driver, output_id, pair, count, lanes, field_nodes):
    from .access_analysis import AccessAnalysis

    # A field extracted as x[:, f] may acquire a singleton dimension during
    # canonicalization. Both views still address the same component of a record.
    access, streams, selections = AccessAnalysis(), {}, {}
    for node in field_nodes:
        if node.shape not in {(count,), (count, 1)} or node.dtype.value not in {'f32', 'i32'}:
            continue
        source = node
        if node.op == 'reshape' and node.args[0].shape == (count,):
            source = node.args[0]
        fact = access.view(source)
        if fact is None and source.op == 'index' and source.args[0].shape == (2 * count,):
            mapping = tuple(index_map(source.args[0].shape, source.attr('index')))
            if mapping in (((0, 0, 2),), ((0, 1, 2),)):
                selections.setdefault(source.args[0], {}).setdefault(mapping[0][1], []).append(node)
        if (fact is not None and fact.leaf.shape == (count, 2)
                and fact.axes[0].input_axis == 0 and fact.axes[0].multiplier == 1
                and fact.origin in {(0, 0), (0, 1)}):
            streams.setdefault(fact.leaf, {}).setdefault(fact.origin[1], []).append(node)
        elif (fact is not None and len(fact.leaf.shape) == 1 and fact.leaf.shape[0] >= 2 * count
              and fact.axes[0].input_axis == 0 and fact.axes[0].multiplier == 2
              and fact.origin in {(0,), (1,)}):
            streams.setdefault(fact.leaf, {}).setdefault(fact.origin[0], []).append(node)
    streams = {leaf: parts for leaf, parts in streams.items() if len(parts) == 2}
    selections = {expr: parts for expr, parts in selections.items() if len(parts) == 2}
    from . import byte_pair_reduce
    dots = [byte_pair_reduce.plan(n, count, access) for n in pair]
    if (all(dots) and driver.target.triple.startswith('aarch64-')
            and not driver.materialized and not driver.region_values):
        streams = {item[0]: {} for terms in dots for _, a, b in terms for item in (a, b)}
    else:
        dots = None

    def group(body, first, active, packed):
        pg = driver.emit(body, 'arm_predicate', 'vpred', driver.const(body, active))
        cache = {}
        base = driver.binary(body, 'mul', first, driver.const(body, 2))
        if packed and dots:
            values = byte_pair_reduce.emit(driver, body, first, pg, active, dots)
            body.append(Instruction('arm_store_pair', args=(pg, base, *values), attrs={'output': output_id}))
            return
        def bind(views, value):
            for view in views:
                coords = (first,) if len(view.shape) == 1 else (first, driver.const(body, 0))
                cache[driver.group_key(view, coords, 0)] = value
        if packed:
            for leaf, parts in streams.items():
                for field, views in parts.items():
                    dtype = 'vf32' if leaf.dtype.value == 'f32' else 'vi32'
                    value = driver.emit(body, 'arm_load_field', dtype, pg, base,
                                        input=driver.inputs[leaf], field=field)
                    bind(views, value)
        # Two complementary strided slices of a computed vector consume all
        # its lanes. Evaluate it contiguously, then separate the two fields.
        for expr, parts in selections.items():
            words = []
            for half in (0, 1):
                live = min(lanes, 2 * active - half * lanes)
                if live <= 0:
                    words.append(driver.emit(body, 'arm_splat_i32', 'vi32', driver.const(body, 0, 'i32')))
                    continue
                start = base if not half else driver.binary(body, 'add', base, driver.const(body, lanes))
                mask = driver.emit(body, 'arm_predicate', 'vpred', driver.const(body, live))
                v = driver.vector_expression(expr, (start,), 0, mask, body, cache)
                words.append(driver.emit(body, 'arm_reinterpret_i32', 'vi32', v) if expr.dtype.value == 'f32' else v)
            for field, views in parts.items():
                v = driver.emit(body, 'arm_unzip_i32', 'vi32', *words, half=field)
                bind(views, driver.emit(body, 'arm_reinterpret_f32', 'vf32', v) if expr.dtype.value == 'f32' else v)
        values = [driver.vector_expression(n, (first,) if len(n.shape) == 1
                                           else (first, driver.const(body, 0)), 0, pg, body, cache)
                  for n in pair]
        body.append(Instruction('arm_store_pair', args=(pg, base, *values), attrs={'output': output_id}))

    def loops(packed):
        body, inner = [], []
        iv = driver.value('i64')
        first = driver.binary(inner, 'mul', iv, driver.const(inner, lanes))
        group(inner, first, lanes, packed)
        body.append(Instruction('for', attrs={'iv': iv, 'extent': count // lanes}, body=inner))
        if count % lanes:
            group(body, driver.const(body, count - count % lanes), count % lanes, packed)
        return body

    if not streams:
        return loops(False)
    body, condition = [], None
    for leaf in streams:
        for axis, stride in enumerate((1,) if len(leaf.shape) == 1 else (2, 1)):
            actual = driver.view_stride(leaf, axis, body)
            match = driver.binary(body, 'eq', actual, driver.const(body, stride), 'bool')
            condition = match if condition is None else driver.binary(body, 'and', condition, match, 'bool')
    yes, no = loops(True), loops(False)
    body.append(Instruction('if_values', args=(condition,), attrs={'results': (), 'then_count': len(yes)},
                            body=yes + no))
    return body
