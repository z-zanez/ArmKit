"""Lower lane-uniform integer comparisons without occupying SVE data lanes."""
from dataclasses import replace

from .lowering import Instruction, Value, iter_values


_ARITHMETIC = {'arm_integer_add': 'add', 'arm_integer_sub': 'sub', 'arm_integer_mul': 'mul'}
_COMPARISONS = {'arm_integer_' + op: op for op in ('lt', 'le', 'gt', 'ge', 'eq', 'ne')}
_FUNCTIONS = {'arm_stream', 'arm_tile', 'vector_phase'}


def lower(program):
    """Use scalar wrapping arithmetic for predicates with identical active lanes.

    Reads, floating arithmetic and control effects stay in their original order.
    Uniform facts are local to a control-flow path and do not cross outlined
    function boundaries. The original governing predicate is retained exactly.
    """
    def walk(block):
        for ins in block:
            yield ins
            yield from walk(ins.body)

    instructions = tuple(walk([*program.setup, *program.body]))
    if not any(ins.op in _COMPARISONS for ins in instructions):
        return program
    names = {v.name for ins in instructions for v in iter_values((ins.result, ins.args, ins.attrs))}
    serial, changed = 0, False

    def fresh(dtype):
        nonlocal serial
        while True:
            name = 'uniform_scalar_' + str(serial)
            serial += 1
            if name not in names:
                names.add(name)
                return Value(name, dtype)

    def scalar(value, predicate, available, pending, cache, depth=0):
        if depth > 16 or value.dtype != 'vi32':
            return None
        key = value, predicate
        if key in cache:
            return cache[key]
        ins = available.get(value)
        if ins is None:
            return None
        result = None
        if ins.op == 'arm_splat_i32' and ins.args[0].dtype == 'i32':
            result = ins.args[0]
        elif ins.op == 'arm_index_i32' and ins.args[0].dtype == 'i32':
            step = available.get(ins.args[1])
            if step is not None and step.op == 'constant' and step.attrs['value'] == 0:
                result = ins.args[0]
        elif ins.op in _ARITHMETIC and ins.args[0] == predicate:
            args = [scalar(v, predicate, available, pending, cache, depth+1) for v in ins.args[1:]]
            if all(v is not None for v in args):
                result = fresh('i32')
                pending.append(Instruction(_ARITHMETIC[ins.op], result, tuple(args)))
        if result is not None:
            cache[key] = result
        return result

    def process(block, available, cache, boundaries=None, resets=()):
        nonlocal changed
        available, cache = dict(available), dict(cache)
        output = []
        for index, original in enumerate(block):
            if boundaries is not None:
                boundaries.append(len(output))
            if index in resets:
                available, cache = {}, {}
            ins = original
            if ins.op == 'if_values':
                split = ins.attrs['then_count']
                yes, _, _ = process(ins.body[:split], available, cache)
                no, _, _ = process(ins.body[split:], available, cache)
                ins = replace(ins, attrs={**ins.attrs, 'then_count':len(yes)}, body=yes+no)
            elif ins.body:
                nested, _, _ = process(ins.body, {} if ins.op in _FUNCTIONS else available,
                                      {} if ins.op in _FUNCTIONS else cache)
                ins = replace(ins, body=nested)
            if ins.op in _COMPARISONS:
                pg, left, right = ins.args
                pending, local_cache = [], dict(cache)
                a = scalar(left, pg, available, pending, local_cache)
                b = scalar(right, pg, available, pending, local_cache)
                if a is not None and b is not None:
                    condition, zero, empty = fresh('bool'), fresh('i64'), fresh('vpred')
                    output.extend(pending)
                    output.extend((Instruction(_COMPARISONS[ins.op], condition, (a, b)),
                                   Instruction('constant', zero, attrs={'value':0}),
                                   Instruction('arm_predicate', empty, (zero,))))
                    # A masked comparison is false outside pg. A scalar select
                    # of the data vectors would incorrectly discard this fact.
                    ins = Instruction('select', ins.result, (condition, pg, empty))
                    cache, changed = local_cache, True
            output.append(ins)
            if original.result is not None and not original.body:
                available[original.result] = original
        if boundaries is not None:
            boundaries.append(len(output))
        return output, available, cache

    boundaries = []
    resets = {index for region in program.preparations for index in (region.start, region.stop)}
    setup, available, cache = process(program.setup, {}, {}, boundaries, resets)
    body, _, _ = process(program.body, available, cache)
    if not changed:
        return program
    # Shared producers are sliced by setup instruction index after lowering.
    preparations = tuple(replace(region, start=boundaries[region.start], stop=boundaries[region.stop])
                         for region in program.preparations)
    return replace(program, setup=setup, body=body, preparations=preparations)
