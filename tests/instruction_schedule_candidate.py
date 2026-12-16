"""Unenabled instruction-scheduling experiment; see docs/instruction-schedule.md."""
from collections import Counter
from dataclasses import replace

from aks.lowering import Instruction, Value
from aks.register_pressure import acyclic_simd_liveness


_SCALAR = frozenset({
    'constant', 'stride', 'add', 'sub', 'mul', 'div', 'sqrt', 'abs', 'cast',
    'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'select', 'and', 'logical_and',
    'logical_or', 'logical_xor', 'logical_not', 'bf16_encode', 'bf16_decode',
})
_VECTOR = frozenset('arm_' + op for op in (
    'splat', 'splat_i32', 'predicate', 'add', 'sub', 'mul', 'div', 'sqrt', 'abs',
    'fma', 'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'select', 'logical_and',
    'logical_or', 'logical_xor', 'logical_not', 'cast', 'half_round', 'bfloat_round',
    'reinterpret_i32', 'reinterpret_f32', 'i32_to_f32', 'shift_right_i32',
    'fexpa', 'scale', 'to_predicate', 'predicate_to_integer', 'index_i32', 'any',
    'integer_add', 'integer_sub', 'integer_mul', 'integer_and', 'integer_or',
    'integer_xor', 'integer_select', 'integer_lt', 'integer_gt', 'integer_le',
    'integer_ge', 'integer_eq', 'integer_ne', 'integer_uge',
))
_READS = frozenset({'load', 'workspace_load', 'arm_load', 'arm_load_i32',
                    'arm_source_words', 'arm_workspace_load', 'arm_workspace_load_i32'})
_ALLOWED = _SCALAR | _VECTOR | _READS


def _values(item):
    if isinstance(item, Value):
        yield item
    elif isinstance(item, (tuple, list)):
        for value in item:
            yield from _values(value)
    elif isinstance(item, dict):
        for value in item.values():
            yield from _values(value)


def _operands(ins):
    return set(_values((ins.args, ins.attrs)))


def _class(value):
    if value.dtype == 'vpred':
        return 1
    if value.dtype.startswith('v') or value.dtype in {'f32', 'f64'}:
        return 0
    return 2


def _eligible(ins):
    return (ins.result is not None and not ins.body
            and ins.op in _ALLOWED)


def _integer_peak(block, live_out):
    live = {v for v in live_out if _class(v) == 2}
    peak = len(live)
    for ins in reversed(block):
        live.discard(ins.result)
        live.update(v for v in _operands(ins) if _class(v) == 2)
        peak = max(peak, len(live))
    return peak


def schedule_window(block, live_out=()):
    """Keep instruction/operand identities and read order; reduce local SSA peak.

    Unknown operations, writes, control and ZA state are hard boundaries in the
    caller. The bounded backward list schedule never clones or speculates work.
    These counts are pre-allocation liveness, not physical register estimates.
    """
    if not 3 <= len(block) <= 2048 or not all(_eligible(ins) for ins in block):
        return block
    end = Instruction('schedule_live_out', args=tuple(live_out))
    old = acyclic_simd_liveness([*block, end])
    # Arm has 32 SIMD registers. Leave headroom for loop state, address lowering
    # and backend temporaries; low-pressure windows retain native scheduling.
    if old is None or old['simd_values'] <= 24:
        return block
    definitions = {ins.result: i for i, ins in enumerate(block)}
    if len(definitions) != len(block):
        return block
    inputs = [_operands(ins) for ins in block]
    parents, users, last_read = [], [set() for _ in block], None
    for i, ins in enumerate(block):
        required = {definitions[value] for value in inputs[i] if value in definitions}
        if any(index >= i for index in required):
            return block
        if ins.op in _READS:
            if last_read is not None:
                required.add(last_read)
            last_read = i
        parents.append(required)
        for index in required:
            users[index].add(i)
    # Demand-first traversal handles deep expression trees that a one-step
    # live-set heuristic misses. Shared producers still execute exactly once.
    demand, ordered = [], []
    for i, required in enumerate(parents):
        order = sorted(required, key=lambda p:(-demand[p],p))
        held, peak = 0, int(_class(block[i].result) == 0)
        for parent in order:
            peak = max(peak, demand[parent]+held)
            held += int(_class(block[parent].result) == 0 and block[parent].result in inputs[i])
        demand.append(max(peak,held))
        ordered.append(order)
    tree, visited = [], set()
    for root in sorted((i for i,group in enumerate(users) if not group), key=lambda i:(-demand[i],i)):
        stack = [(root,False)]
        while stack:
            i,done = stack.pop()
            if i in visited:
                continue
            if done:
                tree.append(block[i])
                visited.add(i)
            else:
                stack.append((i,True))
                stack.extend((p,False) for p in reversed(ordered[i]))
    live = set(live_out)
    limits = (old['simd_values'], old['predicate_values'], _integer_peak(block, live_out))
    ready = {i for i, successors in enumerate(users) if not successors}
    remaining, reverse = [len(group) for group in users], []
    while ready:
        counts = [0, 0, 0]
        for value in live:
            counts[_class(value)] += 1
        def priority(i):
            removed = {block[i].result} & live
            added = inputs[i] - live
            delta = [0, 0, 0]
            for value in added:
                delta[_class(value)] += 1
            for value in removed:
                delta[_class(value)] -= 1
            overflow = sum(max(0, count+change-limit) for count,change,limit in zip(counts,delta,limits))
            return (overflow, *delta, -i)
        chosen = min(ready, key=priority)
        if priority(chosen)[0]:
            reverse = []
            break
        ready.remove(chosen)
        reverse.append(block[chosen])
        live.discard(block[chosen].result)
        live.update(inputs[chosen])
        for parent in parents[chosen]:
            remaining[parent] -= 1
            if not remaining[parent]:
                ready.add(parent)
    best, best_peak = block, old['simd_values']
    for candidate in (tree, list(reversed(reverse))):
        if len(candidate) != len(block) or candidate == block:
            continue
        new = acyclic_simd_liveness([*candidate, end])
        if (new is not None and new['simd_values'] < best_peak
                and all(new[key] <= old[key] for key in ('predicate_values', 'vector_values', 'scalar_float_values'))
                and _integer_peak(candidate, live_out) <= limits[2]):
            best, best_peak = candidate, new['simd_values']
    return best


def schedule_instructions(body, setup=()):
    """Reorder only within basic blocks; leave preparation setup positions intact."""
    uses = Counter()
    def count(block):
        for ins in block:
            uses.update(_operands(ins))
            count(ins.body)
    count(setup)
    count(body)

    def window(block):
        local = Counter(v for ins in block for v in _operands(ins))
        live_out = tuple(ins.result for ins in block if uses[ins.result] > local[ins.result])
        return schedule_window(block, live_out)

    def walk(block):
        output, pending = [], []
        for ins in block:
            if _eligible(ins):
                pending.append(ins)
                continue
            output.extend(window(pending))
            pending = []
            if ins.body and not ins.attrs.get('math_group'):
                if ins.op == 'if_values':
                    split = ins.attrs['then_count']
                    nested = walk(ins.body[:split]) + walk(ins.body[split:])
                else:
                    nested = walk(ins.body)
                ins = replace(ins, body=nested)
            output.append(ins)
        output.extend(window(pending))
        return output
    return walk(body)
