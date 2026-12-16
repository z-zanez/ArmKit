"""Test-only one-iteration operand pipelining for read-only reductions.

The transform carries loaded values in SSA registers, not rotating workspace.
Jobs 1840628/1840629 reject unconditional use; keep production lowering intact.
"""
from dataclasses import replace

from aks.lowering import Instruction, Value
from aks.pipeline_dependencies import _values
from aks.register_pressure import acyclic_simd_liveness


_READS = frozenset(('load', 'workspace_load', 'arm_load', 'arm_load_i32',
    'arm_source_words', 'arm_source_halfs', 'arm_workspace_load', 'arm_workspace_load_i32',
    'arm_gather', 'arm_packed_load', 'arm_integer_load', 'arm_half_load'))
_SCALAR = frozenset(('constant', 'stride', 'add', 'sub', 'mul', 'div', 'idiv', 'rem',
    'sqrt', 'abs', 'cast', 'maximum', 'minimum', 'lt', 'gt', 'le', 'ge', 'eq', 'ne',
    'select', 'and', 'or', 'logical_and', 'logical_or', 'logical_xor', 'logical_not'))
_VECTOR = frozenset('arm_' + op for op in (
    'splat', 'splat_i32', 'predicate', 'full_predicate', 'add', 'sub', 'mul', 'div',
    'sqrt', 'abs', 'maximum', 'minimum', 'fma', 'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'select', 'logical_and',
    'logical_or', 'logical_xor', 'logical_not', 'half_round', 'bfloat_round',
    'reinterpret_i32', 'reinterpret_f32', 'i32_to_f32', 'shift_right_i32',
    'fexpa', 'scale', 'to_predicate', 'predicate_to_integer', 'index_i32', 'any',
    'integer_add', 'integer_sub', 'integer_mul', 'integer_and', 'integer_or',
    'integer_xor', 'integer_select', 'integer_lt', 'integer_gt', 'integer_le',
    'integer_ge', 'integer_eq', 'integer_ne', 'integer_uge',
    'horizontal_sum', 'horizontal_max', 'horizontal_min',
    'horizontal_sum_i32', 'horizontal_max_i32', 'horizontal_min_i32'))
_TYPES = frozenset(('i64', 'i32', 'f32', 'f64', 'bool', 'vf32', 'vi32', 'vpred'))


def reduction_stages(loop):
    """Prove address independence and derive a live producer/consumer frontier."""
    if (loop.op not in ('reduce', 'reduce_group') or loop.attrs.get('register_pipeline')
            or type(loop.attrs.get('extent')) is not int or not 2 <= loop.attrs['extent'] < 2**63
            or not 1 <= len(loop.body) <= 512):
        return None
    iv = loop.attrs.get('iv')
    accs = (loop.attrs.get('acc'),) if loop.op == 'reduce' else loop.attrs.get('accs', ())
    results = (loop.result,) if loop.op == 'reduce' else loop.attrs.get('results', ())
    initials = ((loop.attrs.get('initial', 0),) if loop.op == 'reduce'
                else loop.attrs.get('initials', (0,) * len(accs)))
    if (not isinstance(iv, Value) or iv.dtype != 'i64' or not 1 <= len(accs) <= 8
            or len(accs) != len(results) or len(accs) != len(loop.args)
            or not isinstance(initials, (tuple, list)) or len(initials) != len(accs)
            or len(set(loop.args)) != len(loop.args)
            or any(isinstance(v, Value) and v.dtype == 'vpred' for v in accs)
            or any(not isinstance(v, Value) or v.dtype not in _TYPES for v in (*accs, *results, *loop.args))
            or len(set((*accs, *results, iv))) != len(accs) + len(results) + 1
            or any(isinstance(v, Value) and v.dtype != a.dtype for v, a in zip(initials, accs))
            or any(a.dtype != b.dtype or a.dtype != c.dtype for a, b, c in zip(accs, results, loop.args))):
        return None
    definitions, dependencies = {}, {}
    for ins in loop.body:
        if (ins.body or ins.op not in _READS | _SCALAR | _VECTOR
                or not isinstance(ins.result, Value) or ins.result.dtype not in _TYPES
                or ins.result in definitions or ins.result in (*accs, iv)):
            return None
        uses = set(_values((ins.args, ins.attrs)))
        if ins.result in uses:
            return None
        definitions[ins.result] = ins
        dependencies[ins.result] = uses
    if any(isinstance(v, Value) and v in set(definitions) | set(accs) | {iv} for v in initials):
        return None
    available = set(accs) | {iv}
    for ins in loop.body:
        if any(v in definitions and v not in available for v in dependencies[ins.result]):
            return None
        available.add(ins.result)
    loads = [ins.result for ins in loop.body if ins.op in _READS]
    if not loads:
        return None
    selected, pending = set(), list(loads)
    while pending:
        value = pending.pop()
        if value in accs:
            return None
        if value in selected or value not in definitions:
            continue
        selected.add(value)
        pending.extend(dependencies[value])
    producer = [i for i in loop.body if i.result in selected]
    consumer = [i for i in loop.body if i.result not in selected]
    needed = set(loop.args)
    for ins in consumer:
        needed.update(dependencies[ins.result])
    frontier = tuple(i.result for i in producer if i.result in needed)
    if (not frontier or len(frontier) > 8
            or any(v not in definitions or v in selected for v in loop.args)):
        return None
    # Pre-allocation budget, not a promise that the backend will avoid spills.
    live = acyclic_simd_liveness([*loop.body, Instruction('pipeline_live_out', args=loop.args)])
    carried = sum(v.dtype.startswith('v') and v.dtype != 'vpred' or v.dtype in ('f32', 'f64') for v in frontier)
    predicates = sum(v.dtype == 'vpred' for v in frontier)
    if live is None or live['simd_values'] + carried > 24 or live['predicate_values'] + predicates > 8:
        return None
    return producer, consumer, frontier, tuple(accs), tuple(results)


def pipeline_readonly_reductions(lowerer, body):
    """Keep every arithmetic update in order and issue exactly the original reads.

    Unknown effects, writes, assertions, state-dependent addresses, dynamic trips
    and nested reduction bodies retain their original lowering. The last load is
    bounded by the original trip count, including masked tails.
    """
    def mapped(item, names):
        if isinstance(item, Value): return names.get(item, item)
        if isinstance(item, tuple): return tuple(mapped(v, names) for v in item)
        if isinstance(item, list): return [mapped(v, names) for v in item]
        if isinstance(item, dict): return {k: mapped(v, names) for k, v in item.items()}
        return item

    def clone(block, names, final=None):
        names, emitted = dict(names), []
        for ins in block:
            value = final.get(ins.result) if final else None
            value = value or lowerer.value(ins.result.dtype)
            args, attrs = mapped(ins.args, names), mapped(ins.attrs, names)
            names[ins.result] = value
            emitted.append(replace(ins, result=value, args=args, attrs=attrs, body=[]))
        return emitted, names

    def initial(value, dtype, preheader):
        if isinstance(value, Value): return value
        if dtype in ('vf32', 'vi32'):
            scalar = lowerer.const(preheader, value, 'f32' if dtype == 'vf32' else 'i32')
            return lowerer.emit(preheader, 'arm_splat' if dtype == 'vf32' else 'arm_splat_i32', dtype, scalar)
        return lowerer.const(preheader, value, dtype)

    def transform(loop, stages):
        producer, consumer, frontier, accs, results = stages
        iv, extent = loop.attrs['iv'], loop.attrs['extent']
        preheader = []
        zero = lowerer.const(preheader, 0)
        first, names = clone(producer, {iv: zero})
        preheader.extend(first)
        pending = tuple(names[v] for v in frontier)
        originals = ((loop.attrs.get('initial', 0),) if loop.op == 'reduce'
                     else loop.attrs.get('initials', (0,) * len(accs)))
        initials = tuple(initial(value, acc.dtype, preheader) for value, acc in zip(originals, accs))
        carried = tuple(lowerer.value(v.dtype) for v in frontier)
        published = tuple(lowerer.value(v.dtype) for v in (*accs, *frontier))
        inner = []
        following = lowerer.emit(inner, 'add', 'i64', iv, lowerer.const(inner, 1))
        next_loads, future = clone(producer, {iv: following})
        inner.extend(next_loads)
        compute, current = clone(consumer, dict(zip(frontier, carried)))
        inner.extend(compute)
        updates = tuple(current[v] for v in loop.args) + tuple(future[v] for v in frontier)
        preheader.append(Instruction('reduce_group', args=updates, attrs={
            'iv': iv, 'extent': extent - 1, 'accs': (*accs, *carried), 'results': published,
            'initials': (*initials, *pending), 'unroll': False, 'register_pipeline': 1}, body=inner))
        last = lowerer.const(preheader, extent - 1)
        mapping = {iv: last, **dict(zip(accs, published[:len(accs)])),
                   **dict(zip(frontier, published[len(accs):]))}
        drain, _ = clone(consumer, mapping, dict(zip(loop.args, results)))
        return [*preheader, *drain]

    rewritten = []
    for ins in body:
        stages = reduction_stages(ins)
        if stages is not None:
            rewritten.extend(transform(ins, stages))
        elif ins.op in ('for', 'if'):
            rewritten.append(replace(ins, body=pipeline_readonly_reductions(lowerer, ins.body)))
        else:
            rewritten.append(ins)
    return rewritten
