"""Explicit finite, nonpositive FP32 exponential approximations.

The caller opts into the domain and default floating-control contract. Values
below -87 may be floored; exceptions and floating status are not specified.
Default exp never reaches these lowerings. Other backends may compute exp
more accurately instead.
"""
from itertools import zip_longest

MODES = frozenset(('nonpositive-table', 'nonpositive-linear'))


def lower(l, pg, value, body, mode):
    if mode not in MODES:
        raise ValueError('unknown exp approximation')

    def vector(x):
        return l.emit(body, 'arm_splat', 'vf32', l.const(body, x, 'f32'))

    value = l.emit(body, 'arm_maximum', 'vf32', pg, value, vector(-87.))
    shift = vector(196735.)
    encoded = l.emit(body, 'arm_fma', 'vf32', pg, shift, value, vector(1.4426950408889634))
    result = l.emit(body, 'arm_fexpa', 'vf32', encoded)
    if mode == 'nonpositive-linear':
        count = l.emit(body, 'arm_sub', 'vf32', pg, encoded, shift)
        residual = l.emit(body, 'arm_fma', 'vf32', pg, value, count, vector(-0.6931471805599453))
        result = l.emit(body, 'arm_fma', 'vf32', pg, result, result, residual)
    return result


def group(l, pg, values, body, mode):
    chains, results = [], []
    for value in values:
        chain = []
        results.append(lower(l, pg, value, chain, mode))
        chains.append(chain)
    body.extend(ins for stage in zip_longest(*chains) for ins in stage if ins is not None)
    return results


def group_for_node(node, l, pg, values, body, consume=None):
    mode = dict(node.attrs).get('approximation')
    if mode is None:
        from .sve_math import exp_group_f32
        return exp_group_f32(l, pg, values, body, consume) if consume is not None else exp_group_f32(l, pg, values, body)
    results = group(l, pg, values, body, mode)
    if consume is not None:
        consume(body, results)
        return None
    return results


def prepare_column(l, producer, col, pg, body, invariant):
    """Bound a shared shift before reassociating table-exp's encoding bias."""
    attrs = dict(producer.attrs)
    if attrs.get('approximation') != 'nonpositive-table' or attrs.get('direct_difference'):
        return None
    argument = producer.args[0]
    while argument not in l.materialized and argument not in l.region_values:
        if argument.op != 'after' or not l.completed_capture_effect(argument.args[0]):
            break
        argument = argument.args[1]
    else:
        # The stored difference can outlive the operands that produced it.
        return None
    if argument.op != 'sub':
        return None
    left, right = argument.args
    if left.shape != producer.shape or right.shape not in ((), (1, producer.shape[1])):
        return None
    indices = () if not right.shape else (l.const(body, 0), col)
    shift = l.vector_expression(right, indices, -1 if not right.shape else 1, pg, body, dict(invariant))
    def vector(x):return l.emit(body, 'arm_splat', 'vf32', l.const(body, x, 'f32'))
    magnitude = l.emit(body, 'arm_abs', 'vf32', pg, shift)
    bounded = l.emit(body, 'arm_le', 'vpred', pg, magnitude, vector(128.))
    outside = l.emit(body, 'arm_logical_not', 'vpred', pg, bounded)
    unsafe = l.emit(body, 'arm_any', 'bool', outside)
    safe = l.emit(body, 'logical_not', 'bool', unsafe)
    floor = l.emit(body, 'arm_add', 'vf32', pg, shift, vector(-87.))
    factor = vector(1.4426950408889634)
    bias = l.emit(body, 'arm_fma', 'vf32', pg, vector(196735.), shift, vector(-1.4426950408889634))
    return left, shift, floor, factor, bias, safe


def shifted_group(l, plan, coordinates, pg, body, invariant):
    from .lowering import Instruction
    left, shift, floor, factor, bias, safe = plan
    inputs = [l.vector_expression(left, point, 1, pg, body, dict(invariant)) for point in coordinates]
    fast, slow, fast_values, slow_values = [], [], [], []
    chains = []
    for value in inputs:
        chain = []
        bounded = l.emit(chain, 'arm_maximum', 'vf32', pg, value, floor)
        encoded = l.emit(chain, 'arm_fma', 'vf32', pg, bias, bounded, factor)
        fast_values.append(l.emit(chain, 'arm_fexpa', 'vf32', encoded))
        chains.append(chain)
    fast.extend(ins for stage in zip_longest(*chains) for ins in stage if ins is not None)
    differences = [l.emit(slow, 'arm_sub', 'vf32', pg, value, shift) for value in inputs]
    slow_values = group(l, pg, differences, slow, 'nonpositive-table')
    results = tuple(l.value('vf32') for _ in inputs)
    body.append(Instruction('if_values', args=(safe, *fast_values, *slow_values),
        attrs={'results': results, 'then_count': len(fast), 'bounded_exp_shift': True}, body=fast + slow))
    return results


def version_loop(l, loop, plan):
    """Keep the shift check outside the complete row-reduction loop."""
    if plan is None:
        return loop
    from dataclasses import replace
    from .lowering import Instruction
    from .column_export import remap
    from .native_bfloat import _clone
    arms = []
    for fast in (True, False):
        mapping, body = {}, []
        for ins in loop.body:
            if ins.attrs.get('bounded_exp_shift'):
                count, split = len(ins.attrs['results']), ins.attrs['then_count']
                values = ins.args[1:1 + count] if fast else ins.args[1 + count:]
                selected = ins.body[:split] if fast else ins.body[split:]
                body.extend(selected)
                mapping.update(zip(ins.attrs['results'], values))
            else:
                body.append(replace(ins, args=remap(ins.args, mapping), attrs=remap(ins.attrs, mapping)))
        chosen = replace(loop, args=remap(loop.args, mapping), body=body)
        cloned, names = _clone([chosen], l)
        arms.append((cloned, tuple(names.get(v,v) for v in loop.attrs['results'])))
    return Instruction('if_values', args=(plan[-1], *arms[0][1], *arms[1][1]),
        attrs={'results': loop.attrs['results'], 'then_count': len(arms[0][0]), 'bounded_exp_column': True},
        body=arms[0][0] + arms[1][0])
