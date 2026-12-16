"""Closed preparation/compute loops sharing the driver's existing ZA state.

Only explicit FA64 targets with equal ordinary and streaming vector lengths
can execute the selected preparation instructions in the same streaming call.
The candidate retains the scalar status ABI for checked reference reads.
"""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

from .lowering import Instruction, Value
from .sme_outline import stream_regions
from .vector_phases import definitions, uses, walk


_PREPARATION = frozenset('''constant stride load workspace_load workspace_store
    workspace_begin workspace_touch cast bf16_decode add sub mul idiv rem
    trunc_div bit_and bit_or bit_xor shift_left shift_right logical_xor
    eq ne lt le gt ge select logical_and logical_or logical_not and or
    arm_add arm_mul arm_predicate arm_predicate_bytes arm_predicate_halfs arm_predicate_words
    arm_full_predicate arm_splat arm_splat_i32 arm_index_i32 arm_gather
    arm_load_i8 arm_load_f16 arm_load_bf16 arm_half_bits arm_any arm_extract
    arm_integer_add arm_integer_sub arm_integer_mul arm_integer_lt arm_integer_ge
    arm_integer_eq arm_integer_ne arm_integer_trunc_div arm_cast
    arm_integer_bit_and arm_integer_bit_or arm_integer_shift_left arm_integer_select
    arm_logical_and arm_logical_or arm_logical_xor arm_workspace_load arm_workspace_load_i32
    arm_workspace_store arm_workspace_store_i32 reference_vector_read'''.split())
_CONTROL = frozenset(('for', 'if', 'if_value', 'if_values'))

# Vector integer division/logical operations and arm_cast lower to SVE
# instructions under FA64. BF16 vector rounding uses the explicitly
# streaming-compatible helper. Scalar saturating casts instead call the
# ordinary aks_sat_integer helper, whose mode/ZA contract is not established.


def inline(block, *, resident_io=False, bfloat_preparation=False):
    """Flatten only proved shared-ZA calls, keeping nested tile/FPCR contracts."""
    result = []
    for ins in block:
        if ins.op == 'arm_stream':
            allowed = ins.attrs == {'shared_za': True}
            if resident_io:
                allowed |= ins.attrs in ({'shared_za': True, 'resident_state': 'load'},
                                         {'shared_za': True, 'resident_state': 'store'})
            if not allowed:
                raise ValueError('unproved stream ownership or FPCR contract')
            result.extend(ins.body)
            continue
        allowed_preparation = _PREPARATION | _CONTROL
        if bfloat_preparation:
            # Integer-only, always-inline streaming-compatible conversion.
            allowed_preparation = allowed_preparation | {'arm_bfloat_round'}
        if ins.op not in allowed_preparation:
            raise ValueError('unproved streaming preparation')
        if ins.op == 'cast' and ins.attrs.get('saturate'):
            raise ValueError('ordinary scalar saturation helper')
        if ins.op not in _CONTROL and ins.body:
            raise ValueError('unproved preparation control')
        attrs = dict(ins.attrs)
        if ins.op == 'if_values':
            split = attrs['then_count']
            first = inline(ins.body[:split], resident_io=resident_io, bfloat_preparation=bfloat_preparation)
            body = first + inline(ins.body[split:], resident_io=resident_io, bfloat_preparation=bfloat_preparation)
            attrs['then_count'] = len(first)
        else:
            body = inline(ins.body, resident_io=resident_io, bfloat_preparation=bfloat_preparation)
        result.append(replace(ins, attrs=attrs, body=body))
    return result


def lower(program, target, *, require_uniform=False):
    if ('sme-fa64' not in target.features or not program.sve_bits
            or program.sve_bits != target.sve_bits or target.sve_bits != target.sme_bits):
        return program
    all_instructions = tuple(walk([*program.setup, *program.body]))
    total = Counter(v for ins in all_instructions for v in uses(ins))
    occupied = {v.name for ins in all_instructions for v in definitions(ins)}
    occupied.update(v.name for v in total)
    serial = 0

    def fresh(dtype):
        nonlocal serial
        while True:
            name = f'retained_stream_{serial}'
            serial += 1
            if name not in occupied:
                occupied.add(name)
                return Value(name, dtype)

    def candidate(ins):
        if (ins.op != 'for' or ins.attrs.get('retained_fallback') or ins.attrs.get('start', 0) != 0
                or ins.attrs.get('step', 1) != 1):
            return None
        extent = ins.attrs.get('extent')
        if not (type(extent) is int and extent > 1 or isinstance(extent, Value) and extent.dtype == 'i64'):
            return None
        instructions = tuple(walk([ins]))
        if require_uniform and not any(i.attrs.get('uniform_integer') for i in instructions):
            return None
        if not any(i.op == 'arm_stream' for i in instructions):
            return None
        declared = {v for i in instructions for v in definitions(i)}
        local = Counter(v for i in instructions for v in uses(i))
        if any(total[v] != local[v] for v in declared):
            return None
        captures = tuple(dict.fromkeys(v for i in instructions for v in uses(i) if v not in declared))
        if len(captures) > 16 or any(v.dtype != 'i64' for v in captures):
            return None
        try:
            body = inline([ins])
            stream = Instruction('arm_stream', args=captures,
                attrs={'shared_za': True, 'retained_loop': True, 'returns_status': True}, body=body)
            stream_regions(SimpleNamespace(setup=(), body=[stream]))
        except (ValueError, KeyError):
            return None
        if type(extent) is int:
            return [stream]
        # One product has no repeated transition to amortize. Preserve its
        # original body (and the empty-loop behavior) through a scalar trip
        # guard, independent of matrix shape or operator name.
        one, active, ordinary = fresh('i64'), fresh('bool'), fresh('bool')
        fallback = replace(ins, attrs={**ins.attrs, 'retained_fallback': True})
        return [Instruction('constant', one, attrs={'value': 1}),
                Instruction('gt', active, (extent, one)),
                Instruction('if', args=(active,), body=[stream]),
                Instruction('logical_not', ordinary, (active,)),
                Instruction('if', args=(ordinary,), body=[fallback])]

    def rewrite(block):
        result = []
        for ins in block:
            selected = candidate(ins)
            if selected is not None:
                result.extend(selected)
            elif ins.op in _CONTROL and not ins.attrs.get('retained_fallback'):
                attrs = dict(ins.attrs)
                if ins.op == 'if_values':
                    split = attrs['then_count']
                    first = rewrite(ins.body[:split])
                    body = first + rewrite(ins.body[split:])
                    attrs['then_count'] = len(first)
                else:
                    body = rewrite(ins.body)
                result.append(replace(ins, attrs=attrs, body=body))
            else:
                result.append(ins)
        return result

    return replace(program, body=rewrite(program.body))
