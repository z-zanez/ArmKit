"""Explicit fast-mode FP32 root estimates with guarded hardware fallback."""
from itertools import zip_longest
from contextvars import ContextVar

from .lowering import Instruction

_LEGACY_RSQRT = ContextVar('aks_legacy_rsqrt', default=False)


def _legacy_lower(lowerer, *args, **kwargs):
    """Reconstruct old source without changing another compilation's math."""
    token = _LEGACY_RSQRT.set(True)
    try:
        return lowerer(*args, **kwargs)
    finally:
        _LEGACY_RSQRT.reset(token)


def legacy_program(kernel, schedule, target):
    if (schedule.matrix_engine != 'sve' or schedule.math_mode != 'fast'
            or not any(root_kind(node) == 'rsqrt' for node in kernel.nodes)):
        return None
    from .arm import lower_sve
    return _legacy_lower(lower_sve, kernel, schedule, target)


def root_kind(node):
    if node.op == 'sqrt' and node.dtype.value == 'f32':
        return 'sqrt'
    if (node.op == 'div' and node.dtype.value == 'f32'
            and node.args[0].op == 'constant' and node.args[0].attr('value') == 1
            and node.args[1].op == 'sqrt'):
        return 'rsqrt'
    return None


def root_input(node):
    return node.args[1].args[0] if root_kind(node) == 'rsqrt' else node.args[0]


def _estimate(l, pg, x, body, kind):
    if kind == 'sqrt':
        def vf(value):
            return l.emit(body, 'arm_splat', 'vf32', l.const(body, value, 'f32'))
        def mul(a, b):
            return l.emit(body, 'arm_mul', 'vf32', pg, a, b)
        def fma(a, b, c):
            return l.emit(body, 'arm_fma', 'vf32', pg, a, b, c)
        reciprocal = l.emit(body, 'arm_rsqrte', 'vf32', x)
        root = mul(x, reciprocal)
        residual = fma(vf(1.), mul(reciprocal, vf(-1.)), root)
        # (1-e)^(-1/2) = 1 + e/2 + 3e^2/8 + O(e^3).
        correction = fma(vf(1/2), residual, vf(3/8))
        return fma(root, mul(root, residual), correction)
    if not _LEGACY_RSQRT.get():
        def vf(value):
            return l.emit(body, 'arm_splat', 'vf32', l.const(body, value, 'f32'))
        def mul(a, b):
            return l.emit(body, 'arm_mul', 'vf32', pg, a, b)
        def fma(a, b, c):
            return l.emit(body, 'arm_fma', 'vf32', pg, a, b, c)
        r = l.emit(body, 'arm_rsqrte', 'vf32', x)
        # Form (x*r)*r: r*r can overflow at small normal exponents.
        t = mul(mul(x, r), r)
        correction = fma(vf(-5/4), vf(3/8), t)
        correction = fma(vf(15/8), correction, t)
        return mul(r, correction)
    y = l.emit(body, 'arm_rsqrte', 'vf32', x)
    for _ in range(2):
        # (x*y)*y stays near one across normal exponents; y*y can overflow.
        xy = l.emit(body, 'arm_mul', 'vf32', pg, x, y)
        correction = l.emit(body, 'arm_rsqrts', 'vf32', xy, y)
        y = l.emit(body, 'arm_mul', 'vf32', pg, y, correction)
    return l.emit(body, 'arm_mul', 'vf32', pg, x, y) if kind == 'sqrt' else y


def _hardware(l, pg, x, body, kind):
    result = l.emit(body, 'arm_sqrt', 'vf32', pg, x)
    if kind == 'rsqrt':
        one = l.emit(body, 'arm_splat', 'vf32', l.const(body, 1., 'f32'))
        result = l.emit(body, 'arm_div', 'vf32', pg, one, result)
    return result


def root_group_f32(l, pg, values, body, kind, consume=None):
    if kind not in ('sqrt', 'rsqrt') or not values:
        raise ValueError('nonempty sqrt/rsqrt group required')
    low = l.emit(body, 'arm_splat_i32', 'vi32', l.const(body, 0x00800000, 'i32'))
    high = l.emit(body, 'arm_splat_i32', 'vi32', l.const(body, 0x7f800000, 'i32'))
    special = None
    for x in values:
        bits = l.emit(body, 'arm_reinterpret_i32', 'vi32', x)
        normal_low = l.emit(body, 'arm_integer_uge', 'vpred', pg, bits, low)
        above = l.emit(body, 'arm_integer_uge', 'vpred', pg, bits, high)
        below = l.emit(body, 'arm_logical_not', 'vpred', pg, normal_low)
        # The extra operand records a proven equivalent unsigned interval test.
        # C benefits from compact classification; LLVM retains its existing form.
        bad = l.emit(body, 'arm_logical_or', 'vpred', pg, below, above, bits,
                     unsigned_interval=(0x00800000, 0x7f800000))
        special = bad if special is None else l.emit(body, 'arm_logical_or', 'vpred', pg, special, bad)
    needs_repair = l.emit(body, 'arm_any', 'bool', special)
    ordinary = l.binary(body, 'eq', needs_repair, l.const(body, False, 'bool'), 'bool')
    chains, results = [], []
    for x in values:
        chain = []
        results.append(_estimate(l, pg, x, chain, kind))
        chains.append(chain)
    fast = [ins for stage in zip_longest(*chains) for ins in stage if ins is not None]
    repair = []
    corrected = [_hardware(l, pg, x, repair, kind) for x in values]
    if consume is None:
        merged = tuple(l.value('vf32') for _ in values)
        body.append(Instruction('if_values', args=(ordinary, *results, *corrected),
            attrs={'results': merged, 'then_count': len(fast), 'math_group': kind}, body=fast+repair))
        return merged
    consume(fast, results)
    consume(repair, corrected)
    body.append(Instruction('if', args=(ordinary,), attrs={'math_group': kind+'-fast'}, body=fast))
    body.append(Instruction('if', args=(needs_repair,), attrs={'math_group': kind+'-repair'}, body=repair))


def root_f32(l, pg, value, body, kind):
    return root_group_f32(l, pg, (value,), body, kind)[0]
