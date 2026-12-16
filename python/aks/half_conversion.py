"""Remove repeated software BF16 rounding without changing FP16 operations."""
from dataclasses import replace

from .lowering import Instruction, Value, iter_values


def fuse_bfloat_encodings(program, *, integer_nan=False):
    """Encode a sole adjacent cast consumer without reconstructing FP32."""
    from collections import Counter
    from .vector_phases import walk
    if not any(ins.op == 'arm_bfloat_round' and (integer_nan or ins.attrs.get('scalar_cast'))
               for ins in walk([*program.setup, *program.body])):
        return program
    uses = Counter(value for ins in walk([*program.setup, *program.body])
                   for value in iter_values((ins.args, ins.attrs)))
    changed = False

    def fold(block):
        nonlocal changed
        result = []
        for ins in block:
            previous = result[-1] if result else None
            if (ins.op == 'arm_half_bits' and ins.attrs.get('storage') == 'bf16'
                    and previous is not None and previous.op == 'arm_bfloat_round'
                    and previous.attrs in ({}, {'scalar_cast': False}, {'scalar_cast': True})
                    and (integer_nan or previous.attrs.get('scalar_cast'))
                    and previous.result == ins.args[1]
                    and previous.args[0] == ins.args[0] and uses[previous.result] == 1):
                attrs = {} if previous.attrs.get('scalar_cast') else {'scalar_cast': False}
                result[-1] = Instruction('arm_bfloat_encode', ins.result, previous.args, attrs)
                changed = True
                continue
            if ins.body:
                boundary = next((key for key in ('then_count', 'condition_count') if key in ins.attrs), None)
                if boundary is None:
                    ins = replace(ins, body=fold(ins.body))
                else:
                    split = ins.attrs[boundary]
                    yes, no = fold(ins.body[:split]), fold(ins.body[split:])
                    ins = replace(ins, body=yes+no, attrs={**ins.attrs, boundary: len(yes)})
            result.append(ins)
        return result
    setup, body = fold(program.setup), fold(program.body)
    return replace(program, setup=setup, body=body) if changed else program


def needs_bfloat_simplification(body, setup=()):
    """Inspect instruction forms without traversing every operand and attribute."""
    pending = [body, setup]
    while pending:
        for ins in pending.pop():
            if (ins.op == 'arm_bfloat_round'
                    or ins.op == 'arm_half_bits' and ins.attrs.get('storage') == 'bf16'):
                return True
            if ins.body:
                pending.append(ins.body)
    return False


def fold_snapshot_bits(body, setup):
    """Keep a private BF16 read in integer lanes when only its bits are used."""
    from collections import Counter
    uses = Counter()

    def count(block):
        for ins in block:
            uses.update(iter_values((ins.args, ins.attrs)))
            count(ins.body)
    count([*setup, *body])

    def fold(block):
        definitions = {ins.result: ins for ins in block if ins.result is not None}
        replacements, removed = {}, set()
        for ins in block:
            if ins.op != 'arm_half_bits' or ins.attrs.get('storage') != 'bf16':
                continue
            predicate, value = ins.args
            previous = definitions.get(value)
            if (previous is None or previous.op != 'arm_gather' or uses[value] != 1
                    or previous.args[0] != predicate
                    or previous.attrs.get('storage') != 'bf16'
                    or previous.attrs.get('memory_storage') != 'bf16'
                    or not previous.attrs.get('dynamic_workspace')
                    or previous.attrs.get('raw_bits')):
                continue
            fallback = Value(ins.result.name + '_fallback_bits', 'vi32')
            splat = definitions.get(previous.args[2])
            constant = definitions.get(splat.args[0]) if splat is not None and splat.op == 'arm_splat' else None
            if constant is not None and constant.op == 'constant' and constant.attrs.get('value') == 0:
                import math
                zero = Value(ins.result.name + '_fallback_scalar', 'i32')
                value = 0x8000 if math.copysign(1, constant.attrs['value']) < 0 else 0
                fallback_body = [Instruction('constant', zero, attrs={'value': value}),
                                 Instruction('arm_splat_i32', fallback, (zero,))]
            else:
                fallback_body = [Instruction('arm_half_bits', fallback, (predicate, previous.args[2]), {'storage': 'bf16'})]
            replacements[id(previous)] = [*fallback_body,
                replace(previous, result=ins.result,
                        args=(*previous.args[:2], fallback, *previous.args[3:]),
                        attrs={**previous.attrs, 'raw_bits': True})]
            removed.add(id(ins))
        result = []
        for ins in block:
            if id(ins) in removed:
                continue
            if id(ins) in replacements:
                result.extend(replacements[id(ins)])
                continue
            if ins.body:
                boundary = next((key for key in ('then_count', 'condition_count') if key in ins.attrs), None)
                if boundary is None:
                    ins = replace(ins, body=fold(ins.body))
                else:
                    split = ins.attrs[boundary]
                    first, second = fold(ins.body[:split]), fold(ins.body[split:])
                    ins = replace(ins, body=first+second, attrs={**ins.attrs, boundary: len(first)})
            result.append(ins)
        return result
    return fold(body), fold(setup)


def simplify_bfloat_rounding(body, setup=()):
    aliases = {}

    def resolve(value):
        while value in aliases:
            value = aliases[value]
        return value

    def collect(block):
        definitions, result = {}, []
        for ins in block:
            if ins.op == 'arm_bfloat_round' and not ins.attrs.get('scalar_cast'):
                predicate, value = ins.args
                value = resolve(value)
                previous = definitions.get(value)
                # Software rounding zeroes the lower 16 bits and quiets NaNs.
                # Repeating it under the same mask cannot change active bits.
                rounded = previous is not None and (
                    previous.op == 'arm_bfloat_round' or
                    (previous.op == 'arm_cast' and previous.attrs.get('target') == 'bf16'))
                if (rounded
                        and previous.args[0] == predicate):
                    aliases[ins.result] = value
                    continue
            if ins.body:
                boundary = next((key for key in ('then_count', 'condition_count')
                                 if key in ins.attrs), None)
                if boundary is None:
                    ins = replace(ins, body=collect(ins.body))
                else:
                    split = ins.attrs[boundary]
                    first, second = collect(ins.body[:split]), collect(ins.body[split:])
                    ins = replace(ins, body=first + second,
                                  attrs={**ins.attrs, boundary: len(first)})
            if ins.result is not None:
                definitions[ins.result] = ins
            result.append(ins)
        return result

    def rewrite(item):
        if isinstance(item, Value):
            return resolve(item)
        if isinstance(item, tuple):
            return tuple(rewrite(value) for value in item)
        if isinstance(item, list):
            return [rewrite(value) for value in item]
        if isinstance(item, dict):
            return {key: rewrite(value) for key, value in item.items()}
        return item

    def finish(block):
        return [replace(ins, args=rewrite(ins.args), attrs=rewrite(ins.attrs),
                        body=finish(ins.body)) for ins in block]

    setup, body = collect(setup), collect(body)
    return fold_snapshot_bits(finish(body), finish(setup))
