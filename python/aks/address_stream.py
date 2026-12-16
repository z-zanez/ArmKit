"""Prove constant byte progress from a selected, straight-line address slice.

These are virtual storage offsets, not cache traffic or a latency prediction.
The caller must establish that supplied captures are invariant in the loop.
No memory value, unresolved relocation, branch body or wrapping expression is
assumed constant. A failed proof leaves the original access unchanged.
"""
from dataclasses import dataclass

from .lowered_work import _fit, _scalar


@dataclass(frozen=True)
class AddressStream:
    iterations: int
    step_bytes: int
    low_byte: int
    high_byte: int


def address_stream(body, address, index, iterations, *, unit=1, invariants=None,
                   max_nodes=4096):
    """Bound every offset and its exact increment at fixed invariant captures.

`body` is the already selected address slice, in SSA order. Invariant values
are inclusive integer ranges, not sampled tensor data. `unit` is the actual
load's address unit (e.g. eight for FP64 packed element offsets). The range
contains start addresses only; allocation/width and producer readiness must
be checked separately before inserting any prefetch.
"""
    if any(type(v) is not int or v <= 0 for v in (iterations, unit, max_nodes)):
        raise ValueError('positive iteration count, byte unit and proof budget required')
    if getattr(index, 'dtype', None) != 'i64' or iterations > (1 << 63):
        return None
    known = dict(invariants or {})
    if index in known:
        raise ValueError('loop index cannot be an invariant capture')
    for value, bounds in known.items():
        if (type(bounds) is not tuple or len(bounds) != 2 or
                any(type(v) is not int for v in bounds) or bounds[0] > bounds[1] or
                _fit(bounds, getattr(value, 'dtype', None)) != bounds):
            raise ValueError('invalid invariant integer bounds')
    slopes = dict.fromkeys(known, 0)
    known[index], slopes[index] = (0, iterations-1), 1
    definitions = {}
    for count, ins in enumerate(body):
        if count >= max_nodes or ins.body or ins.op in ('for', 'while', 'reduce', 'reduce_group'):
            return None
        if ins.result is None:
            # The input is an address slice, not an arbitrary effectful block.
            return None
        if ins.result in known or ins.result in definitions:
            return None
        bounds = _scalar(ins, known, definitions, {}, {})
        args = [known.get(v) for v in ins.args]
        ds = [slopes.get(v) for v in ins.args]
        slope = None
        if bounds is not None:
            if bounds[0] == bounds[1]:
                slope = 0
            elif ins.op == 'cast' and len(ds) == 1:
                slope = ds[0]
            elif len(ds) == 2 and all(d is not None for d in ds):
                a, b = ds
                if ins.op == 'add': slope = a+b
                elif ins.op == 'sub': slope = a-b
                elif ins.op == 'mul':
                    if args[0][0] == args[0][1]: slope = args[0][0]*b
                    elif args[1][0] == args[1][1]: slope = args[1][0]*a
                elif ins.op in ('idiv', 'trunc_div', 'rem'):
                    lo, hi = args[0]; c, d = args[1]
                    if lo >= 0 and c == d and c > 0 and a % c == 0:
                        slope = 0 if ins.op == 'rem' else a//c
                    elif lo >= 0 and c == d and c > 0 and lo//c == hi//c:
                        slope = a if ins.op == 'rem' else 0
                elif ins.op in ('minimum', 'maximum') and a == b:
                    slope = a
                elif a == b == 0:
                    slope = 0
            elif ins.op == 'select' and len(ds) == 3:
                if args[0] == (1, 1): slope = ds[1]
                elif args[0] == (0, 0): slope = ds[2]
                elif ds[0] == 0 and ds[1] == ds[2]: slope = ds[1]
        known[ins.result], slopes[ins.result] = bounds, slope
        definitions[ins.result] = ins
    bounds, slope = known.get(address), slopes.get(address)
    if bounds is None or slope is None:
        return None
    low, high = (v*unit for v in bounds)
    step = slope*unit
    if _fit((low, high), 'i64') is None or _fit((step, step), 'i64') is None:
        return None
    return AddressStream(iterations, step, low, high)
