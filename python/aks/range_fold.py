"""Prove a read-only scalar map and ordered sum over an ascending index range."""
from dataclasses import dataclass
from functools import lru_cache

from .control_flow import regions
from .lowering import Instruction
from .reference_views import reference_path


@dataclass(frozen=True)
class Fold:
    cursor: int
    limit: str
    accumulator: int
    expression: object
    tokens: tuple


def value(node):
    while node.op == 'after':
        node = node.args[1]
    return node


def state(node):
    if node.op == 'input' and node.attr('name').startswith('state_'):
        return int(node.attr('name')[6:])
    return None


def analyze(node, condition, region):
    if node.op != 'while_result':
        return None
    # An effectful condition must always execute at its original program point.
    if any(n.op not in {'input', 'lt'} for n in condition.nodes):
        return None
    cond = condition.outputs[0]
    if cond.op != 'lt':
        return None
    cursor = state(cond.args[0])
    limit = cond.args[1]
    if (cursor is None or limit.op != 'input' or not limit.attr('name').startswith('capture_')
            or cond.args[0].dtype.value != 'i32'):
        return None
    if any(n.op not in {'input', 'buffer_input', 'constant', 'after', 'memory_read', 'memory_token',
                        'add', 'sub', 'mul'} or (n.shape and n.op != 'buffer_input') for n in region.nodes):
        return None
    outputs = tuple(value(n) for n in region.outputs)
    advance = outputs[cursor]
    if (advance.op != 'add' or state(value(advance.args[0])) != cursor
            or advance.args[1].op != 'constant' or advance.args[1].attr('value') != 1):
        return None
    accum, expr, tokens = None, None, []
    reads = set()

    @lru_cache(None)
    def mapped(n, dtype):
        n = value(n)
        if n.dtype.value != dtype:
            return False
        if n.op == 'constant':
            return True
        if n.op in {'add', 'sub', 'mul'}:
            return all(mapped(arg, dtype) for arg in n.args)
        if n.op != 'memory_read' or n.args[1].op != 'buffer_input':
            return False
        index = value(n.args[2])
        if state(index) != cursor:
            if dtype == 'i32' or index.op != 'memory_read' or not mapped(index, 'i32'):
                return False
        reads.add(n)
        return True

    for i, out in enumerate(outputs):
        if i == cursor or state(out) == i:
            continue
        if out.op == 'memory_token':
            tokens.append(i)
            continue
        if out.op == 'constant' and value(node.args[i]).op == 'constant' and (
                value(node.args[i]).attr('value') == out.attr('value')):
            continue
        if (accum is not None or out.op != 'add' or state(value(out.args[0])) != i
                or out.dtype.value not in ('f32', 'f64') or not mapped(out.args[1], out.dtype.value)):
            return None
        accum, expr = i, value(out.args[1])
    if accum is None or not reads or reads != {n for n in region.nodes if n.op == 'memory_read'}:
        return None
    return Fold(cursor, limit.attr('name'), accum, expr, tuple(tokens))


def eligible(kernel):
    if not any(n.op == 'while_result' for n in kernel.nodes):
        return False
    if any(n.shape and n.op != 'buffer_input' for n in kernel.nodes):
        return False
    for n in kernel.nodes:
        if n.op == 'while_result' and analyze(n, *(r for _, r in regions(n))) is not None:
            return True
    return False


def sve_program(kernel, schedule, target):
    from dataclasses import replace
    from .lowering import Lowerer
    from .schedule import Schedule
    from .transforms import common_subexpressions
    target.require('sve')
    if not target.sve_bits or schedule != Schedule(matrix_engine='sve', tile=schedule.tile):
        return None
    if not eligible(kernel):
        return None
    # The enclosing scalar control flow keeps its original checked lowering.
    lowerer = Lowerer(common_subexpressions(kernel), Schedule())
    lowerer.fold_vector_bits = target.sve_bits
    lowerer.fold_target = target
    return replace(lowerer.lower(), schedule=schedule, sve_bits=target.sve_bits)


def prefix(lowerer, node, condition, region, bindings, current):
    plan = analyze(node, condition, region)
    if plan is None or current[plan.accumulator] is None or current[plan.cursor] is None:
        return []
    direct, refs, gathered = set(), {}, set()
    for n in region.nodes:
        if n.op != 'memory_read':
            continue
        buf = n.args[1]
        source, chain = reference_path(buf, lowerer.reference_sources)
        ref = lowerer.buffer_refs.get(source)
        if chain or ref is None or ref.kind != 'input' or len(source.shape) != 1:
            return []
        refs[buf] = (ref.slot, source.shape[0])
        if state(value(n.args[2])) == plan.cursor:
            direct.add(source.shape[0])
        else:
            gathered.add(buf)
    # The guard covers all direct accesses. Only an invalid indirect key can
    # still fail inside the read-only fast loop, before a row result is stored.
    b = []
    start = lowerer.materialized_load(current[plan.cursor], (), b)
    stop = lowerer.materialized_load(bindings[plan.limit], (), b)
    lo, hi = lowerer.cast(b, start, 'i64'), lowerer.cast(b, stop, 'i64')
    length = lowerer.emit(b, 'sub', 'i64', hi, lo)
    ok = lowerer.emit(b, 'gt', 'bool', length, lowerer.const(b, 0))
    for guard in (lowerer.emit(b, 'ge', 'bool', lo, lowerer.const(b, 0)),
                  lowerer.emit(b, 'le', 'bool', hi, lowerer.const(b, min(direct)))):
        ok = lowerer.emit(b, 'logical_and', 'bool', ok, guard)
    for slot in sorted({slot for slot, _ in refs.values()}):
        valid = lowerer.emit(b, 'fold_layout', 'bool', slot=slot)
        ok = lowerer.emit(b, 'logical_and', 'bool', ok, valid)
    fast = []
    dtype = plan.expression.dtype.value
    init = lowerer.materialized_load(current[plan.accumulator], (), fast)
    bits = getattr(lowerer, 'fold_vector_bits', None)

    def step(inner, index, acc, pg=None):
        vector = pg is not None
        @lru_cache(None)
        def emit(n):
            n = value(n)
            ty = n.dtype.value
            if n.op == 'constant':
                literal = lowerer.const(inner, n.attr('value'), ty)
                if vector:
                    op = 'arm_f64_splat' if dtype == 'f64' else 'arm_splat'
                    return lowerer.emit(inner, op, 'v' + dtype, literal)
                return literal
            if n.op == 'memory_read':
                slot, count = refs[n.args[1]]
                cursor = value(n.args[2])
                if vector:
                    gather = state(cursor) != plan.cursor
                    args = (pg, emit(cursor)) if gather else (pg, index)
                    vt = ('vi64' if dtype == 'f64' else 'vi32') if ty == 'i32' else 'v' + ty
                    return lowerer.emit(inner, 'fold_vector_gather' if gather else 'fold_vector_load',
                                        vt, *args, slot=slot)
                pos = index
                if state(cursor) != plan.cursor:
                    pos = lowerer.cast(inner, emit(cursor), 'i64')
                    from .atomic_memory import ATOMIC_BOUNDS_STATUS
                    valid = lowerer.emit(inner, 'ge', 'bool', pos, lowerer.const(inner, 0))
                    fits = lowerer.emit(inner, 'lt', 'bool', pos, lowerer.const(inner, count))
                    valid = lowerer.emit(inner, 'logical_and', 'bool', valid, fits)
                    inner.append(Instruction('check', args=(valid,), attrs={'status': ATOMIC_BOUNDS_STATUS}))
                return lowerer.emit(inner, 'fold_load', ty, pos, slot=slot)
            operands = tuple(emit(value(arg)) for arg in n.args)
            if vector:
                return lowerer.emit(inner, ('arm_f64_' if dtype == 'f64' else 'arm_') + n.op,
                                    'v' + dtype, pg, *operands)
            return lowerer.emit(inner, n.op, ty, *operands)

        term = emit(plan.expression)
        if vector:
            return lowerer.emit(inner, 'fold_ordered_sum', dtype, pg, acc, term)
        return lowerer.emit(inner, 'add', dtype, acc, term)

    def loop(origin, trips, initial, width=1, *, vector=False, group=1):
        inner = []
        iv, acc, result = lowerer.value('i64'), lowerer.value(dtype), lowerer.value(dtype)
        offset = lowerer.emit(inner, 'mul', 'i64', iv, lowerer.const(inner, width * group))
        index = lowerer.emit(inner, 'add', 'i64', origin, offset)
        pg = None
        if vector:
            pred_op, pred_ty = (('arm_f64_all_true', 'vpred64') if dtype == 'f64'
                                else ('arm_full_predicate', 'vpred'))
            pg = lowerer.emit(inner, pred_op, pred_ty)
        total = step(inner, index, acc, pg)
        if group == 2:
            following = lowerer.emit(inner, 'add', 'i64', index, lowerer.const(inner, width))
            total = step(inner, following, total, pg)
        fast.append(Instruction('reduce', result, (total,), {'iv':iv, 'acc':acc,
                                'initial':initial, 'extent':trips}, inner))
        return result

    if bits:
        width = bits // int(dtype[1:])
        span = lowerer.const(fast, width)
        chunks = lowerer.emit(fast, 'idiv', 'i64', length, span)
        # When the indexed operand exceeds private L2, expose a second
        # independent gather while preserving the order of the scalar sum.
        from .cache_locality import private_l2_bytes
        cache = private_l2_bytes(lowerer.fold_target) if gathered else None
        if cache and any(refs[buf][1] * buf.dtype.itemsize > cache for buf in gathered):
            two = lowerer.const(fast, 2)
            pairs = lowerer.emit(fast, 'idiv', 'i64', chunks, two)
            init = loop(lo, pairs, init, width, vector=True, group=2)
            paired_chunks = lowerer.emit(fast, 'mul', 'i64', pairs, two)
            offset = lowerer.emit(fast, 'mul', 'i64', paired_chunks, span)
            single_start = lowerer.emit(fast, 'add', 'i64', lo, offset)
            singles = lowerer.emit(fast, 'sub', 'i64', chunks, paired_chunks)
            init = loop(single_start, singles, init, width, vector=True)
        else:
            init = loop(lo, chunks, init, width, vector=True)
        covered = lowerer.emit(fast, 'mul', 'i64', chunks, span)
        lo = lowerer.emit(fast, 'add', 'i64', lo, covered)
        length = lowerer.emit(fast, 'sub', 'i64', length, covered)
    result = loop(lo, length, init)
    lowerer.materialized_store(current[plan.accumulator], (), result, fast)
    lowerer.materialized_store(current[plan.cursor], (), stop, fast)
    for t in plan.tokens:
        if current[t] is not None:
            lowerer.materialized_store(current[t], (), lowerer.const(fast, 0, 'i32'), fast)
    b.append(Instruction('if', args=(ok,), body=fast))
    return b
