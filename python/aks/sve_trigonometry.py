"""Shared FP32 SVE sine/cosine with guarded scalar large-argument repair."""
from .lowering import Instruction


def _repair(l, predicate, value, initial, body, operation):
    # Extract the already evaluated value: never replay memory effects/producers.
    lane, accumulator, result = l.value('i64'), l.value('vf32'), l.value('vf32')
    inner, active_body = [], []
    chosen = l.emit(inner, 'arm_lane_predicate', 'vpred', predicate, lane)
    active = l.emit(inner, 'arm_any', 'bool', chosen)
    scalar = l.emit(active_body, 'arm_extract', 'f32', chosen, value)
    corrected = l.emit(active_body, operation, 'f32', scalar)
    scalar_result = l.value('f32')
    zero = l.const(inner, 0, 'f32')
    inner.append(Instruction('if_value', scalar_result, (active, corrected, zero), body=active_body))
    vector = l.emit(inner, 'arm_splat', 'vf32', scalar_result)
    update = l.emit(inner, 'arm_select', 'vf32', predicate, chosen, vector, accumulator)
    body.append(Instruction('reduce', result, (update,),
                {'iv': lane, 'acc': accumulator, 'extent': l.lanes, 'initial': initial}, inner))
    return result


def _use_trig_instructions(lowerer):
    return lowerer.schedule.matrix_engine == 'sve' and not lowerer.schedule.streaming_packing


def trig_f32(l, pg, value, body, operation):
    if operation not in {'sin', 'cos'}:
        raise ValueError('invalid trigonometric operation')
    if _use_trig_instructions(l):
        return _hardware_trig_f32(l, pg, value, body, operation)
    return _polynomial_trig_f32(l, pg, value, body, operation)


def _hardware_trig_f32(l, pg, value, body, operation):
    # Adapted from Arm optimized-routines sinf/cosf, revision 22bc70e01a192aaeac161143353315f051f3e647.
    # Copyright (c) 2019-2026, Arm Limited. MIT terms: native/sve-trig.LICENSE.
    def vf(number): return l.emit(body, 'arm_splat', 'vf32', l.const(body, number, 'f32'))
    magnitude = l.emit(body, 'arm_abs', 'vf32', pg, value)
    ordinary = l.emit(body, 'arm_lt', 'vpred', pg, magnitude, vf(8192))
    special = l.emit(body, 'arm_logical_not', 'vpred', pg, ordinary)
    safe = l.emit(body, 'arm_select', 'vf32', pg, ordinary, value, vf(0))
    fast = _hardware_trig_approximation(l, pg, safe, magnitude, value, body, operation)
    repair = []
    corrected = _repair(l, special, value, fast, repair, operation)
    needed = l.emit(body, 'arm_any', 'bool', special)
    result = l.value('vf32')
    body.append(Instruction('if_value', result, (needed, corrected, fast), body=repair))
    return result


def _hardware_trig_approximation(l, pg, safe, magnitude, value, body, operation):
    def vf(number): return l.emit(body, 'arm_splat', 'vf32', l.const(body, number, 'f32'))
    def binary(op, a, b): return l.emit(body, 'arm_'+op, 'vf32', pg, a, b)
    def fma(a, b, c): return l.emit(body, 'arm_fma', 'vf32', pg, a, b, c)
    shift = vf(float.fromhex('0x1.8p+23' if operation == 'sin' else '0x1.800002p+23'))
    encoded = fma(shift, safe, vf(float.fromhex('0x1.45f306p-1')))
    count = binary('sub', encoded, shift)
    reduced = safe
    for coefficient in ('-0x1.921fb6p+0', '0x1.777a5cp-25', '0x1.ee59dap-50'):
        reduced = fma(reduced, count, vf(float.fromhex(coefficient)))
    quadrant = l.emit(body, 'arm_reinterpret_i32', 'vi32', encoded)
    factor = l.emit(body, 'arm_trig_select', 'vf32', reduced, quadrant)
    square = l.emit(body, 'arm_trig_square', 'vf32', reduced, quadrant)
    polynomial = vf(0)
    for stage in (4, 3, 2, 1, 0):
        polynomial = l.emit(body, 'arm_trig_mad', 'vf32', polynomial, square, stage=stage)
    fast = binary('mul', factor, polynomial)
    if operation == 'sin':
        tiny = l.emit(body, 'arm_lt', 'vpred', pg, magnitude, vf(2**-12))
        fast = l.emit(body, 'arm_select', 'vf32', pg, tiny, value, fast)
    return fast


def grouped_trig_anchor(kernel):
    """One coordinate-preserving FP32 chain, with bounded surrounding state."""
    if len(kernel.outputs) != 1 or len(kernel.outputs[0].shape) not in (1, 2):
        return None
    anchors = [node for node in kernel.nodes if node.op in {'sin', 'cos'}]
    allowed = {'input', 'constant', 'add', 'sub', 'mul', 'div', 'neg', 'abs', 'relu', 'sin', 'cos'}
    if len(anchors) != 1 or any(node.op not in allowed or node.dtype.value != 'f32' for node in kernel.nodes):
        return None
    return anchors[0]


def trig_group_f32(l, pg, values, body, operation, consume):
    """Interleave independent chains behind one full-group range check."""
    from itertools import zip_longest

    def vi(number): return l.emit(body, 'arm_splat_i32', 'vi32', l.const(body, number, 'i32'))
    mask, limit = vi(0x7fffffff), vi(0x46000000)  # abs(x) >= 8192, including nonfinite values.
    special = None
    for value in values:
        bits = l.emit(body, 'arm_reinterpret_i32', 'vi32', value)
        magnitude = l.emit(body, 'arm_integer_and', 'vi32', pg, bits, mask)
        current = l.emit(body, 'arm_integer_uge', 'vpred', pg, magnitude, limit)
        special = current if special is None else l.emit(body, 'arm_logical_or', 'vpred', pg, special, current)
    needs_repair = l.emit(body, 'arm_any', 'bool', special)
    ordinary = l.binary(body, 'eq', needs_repair, l.const(body, False, 'bool'), 'bool')
    chains, results = [], []
    for value in values:
        chain = []
        magnitude = l.emit(chain, 'arm_abs', 'vf32', pg, value)
        results.append(_hardware_trig_approximation(l, pg, value, magnitude, value, chain, operation))
        chains.append(chain)
    fast = [ins for stage in zip_longest(*chains) for ins in stage if ins is not None]
    consume(fast, results)
    body.append(Instruction('if', args=(ordinary,), attrs={'math_group': operation+'-fast'}, body=fast))
    repair = []
    corrected = [_hardware_trig_f32(l, pg, value, repair, operation) for value in values]
    consume(repair, corrected)
    body.append(Instruction('if', args=(needs_repair,), attrs={'math_group': operation+'-repair'}, body=repair))


def _polynomial_trig_f32(l, pg, value, body, operation):
    if operation not in {'sin', 'cos'}:
        raise ValueError('invalid trigonometric operation')

    def vf(number): return l.emit(body, 'arm_splat', 'vf32', l.const(body, number, 'f32'))
    def vi(number): return l.emit(body, 'arm_splat_i32', 'vi32', l.const(body, number, 'i32'))
    def binary(op, a, b): return l.emit(body, 'arm_'+op, 'vf32', pg, a, b)
    def integer(op, a, b): return l.emit(body, 'arm_integer_'+op, 'vi32', pg, a, b)
    def fma(a, b, c): return l.emit(body, 'arm_fma', 'vf32', pg, a, b, c)

    magnitude = l.emit(body, 'arm_abs', 'vf32', pg, value)
    ordinary = l.emit(body, 'arm_lt', 'vpred', pg, magnitude, vf(8192))
    special = l.emit(body, 'arm_logical_not', 'vpred', pg, ordinary)
    safe = l.emit(body, 'arm_select', 'vf32', pg, ordinary, magnitude, vf(0))
    scaled = binary('mul', safe, vf(0.636619772367581343))
    quadrant = l.emit(body, 'arm_cast', 'vi32', pg, scaled,
                      source='f32', target='i32', rounding='nearest_even', saturate=True)
    count = l.emit(body, 'arm_i32_to_f32', 'vf32', pg, quadrant)
    # Three-piece pi/2 reduction keeps cancellation accurate near quadrant edges.
    reduced = fma(safe, count, vf(-1.5707962512969970703125))
    reduced = fma(reduced, count, vf(-7.54978941586159635335e-8))
    reduced = fma(reduced, count, vf(-5.39030252995776476554e-15))
    square = binary('mul', reduced, reduced)
    sine = vf(-1/39916800)
    for coefficient in (1/362880, -1/5040, 1/120, -1/6):
        sine = fma(vf(coefficient), square, sine)
    sine = fma(reduced, binary('mul', reduced, square), sine)
    cosine = vf(1/479001600)
    for coefficient in (-1/3628800, 1/40320, -1/720, 1/24, -1/2):
        cosine = fma(vf(coefficient), square, cosine)
    cosine = fma(vf(1), square, cosine)
    odd = l.emit(body, 'arm_to_predicate', 'vpred', pg, integer('and', quadrant, vi(1)))
    first, second = (cosine, sine) if operation == 'sin' else (sine, cosine)
    polynomial = l.emit(body, 'arm_select', 'vf32', pg, odd, first, second)
    sign_quadrant = quadrant if operation == 'sin' else integer('add', quadrant, vi(1))
    negative = l.emit(body, 'arm_to_predicate', 'vpred', pg, integer('and', sign_quadrant, vi(2)))
    sign = l.emit(body, 'arm_integer_select', 'vi32', pg, negative, vi(-2147483648), vi(0))
    if operation == 'sin':
        original_bits = l.emit(body, 'arm_reinterpret_i32', 'vi32', value)
        sign = integer('bit_xor', sign, integer('and', original_bits, vi(-2147483648)))
    bits = l.emit(body, 'arm_reinterpret_i32', 'vi32', polynomial)
    fast = l.emit(body, 'arm_reinterpret_f32', 'vf32', integer('bit_xor', bits, sign))
    if operation == 'sin':
        tiny = l.emit(body, 'arm_lt', 'vpred', pg, magnitude, vf(2**-12))
        fast = l.emit(body, 'arm_select', 'vf32', pg, tiny, value, fast)
    repair = []
    corrected = _repair(l, special, value, fast, repair, operation)
    needed = l.emit(body, 'arm_any', 'bool', special)
    result = l.value('vf32')
    body.append(Instruction('if_value', result, (needed, corrected, fast), body=repair))
    return result


def trig_notice(program, prefix):
    from pathlib import Path
    def uses(block):
        return any(ins.op == 'arm_trig_mad' or uses(ins.body) for ins in block)
    if not (uses(program.setup) or uses(program.body)):
        return []
    return [prefix + ' ' + line for line in
            (Path(__file__).parent / 'native/sve-trig.LICENSE').read_text(encoding='utf-8').splitlines()]
