"""Physical half-open byte ranges for workspace dependency proofs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ByteRange:
    start: int
    stop: int

    def __post_init__(self):
        if (type(self.start) is not int or type(self.stop) is not int or
                not 0 <= self.start <= self.stop):
            raise ValueError('invalid workspace byte range')

    def overlaps(self, other):
        return max(self.start, other.start) < min(self.stop, other.stop)


def merge_byte_ranges(regions):
    """Canonical union without filling holes between physical intervals."""
    result = []
    for region in sorted(regions, key=lambda r: (r.start, r.stop)):
        if region.start == region.stop:
            continue
        if result and region.start <= result[-1].stop:
            result[-1] = ByteRange(result[-1].start, max(result[-1].stop, region.stop))
        else:
            result.append(region)
    return tuple(result)


def subtract_byte_ranges(region, covered):
    """Keep every uncovered byte, including interior gaps and partial tails."""
    result, start = [], region.start
    for span in merge_byte_ranges(covered):
        if span.stop <= start:
            continue
        if span.start >= region.stop:
            break
        if span.start > start:
            result.append(ByteRange(start, span.start))
        start = min(region.stop, max(start, span.stop))
    if start < region.stop:
        result.append(ByteRange(start, region.stop))
    return tuple(result)


def validate_preparation_storage(program):
    """Pinned preparation storage cannot overlap any other nonempty allocation.

    Use relocated intervals, not logical base names. Private allocations may
    overlap each other through lifetime reuse, but a shared producer stays live
    for the whole launch and cannot participate in that reuse.
    """
    allocations = program.allocations
    for region in program.preparations:
        if not region.size:
            continue
        own = (region.buffer, region.size, True)
        found = False
        span = ByteRange(region.buffer, region.buffer + region.size)
        for allocation in allocations:
            if allocation == own and not found:
                found = True
                continue
            base, size, _ = allocation
            if span.overlaps(ByteRange(base, base + size)):
                raise ValueError('preparation overlaps another physical workspace allocation')
        if not found:
            raise ValueError('preparation requires a pinned allocation')


def integer_range(ins, known):
    """Bound a local i64 expression; overflow and unproved operations are unknown."""
    if ins.result is None or ins.result.dtype != 'i64':
        return None
    if ins.op == 'constant' and type(ins.attrs.get('value')) is int:
        lo = hi = ins.attrs['value']
    elif ins.op in ('add', 'sub', 'mul') and len(ins.args) == 2:
        a, b = (known.get(v) for v in ins.args)
        if a is None or b is None:
            return None
        if ins.op == 'add':
            lo, hi = a[0] + b[0], a[1] + b[1]
        elif ins.op == 'sub':
            lo, hi = a[0] - b[1], a[1] - b[0]
        else:
            products = [x * y for x in a for y in b]
            lo, hi = min(products), max(products)
    elif ins.op == 'select' and len(ins.args) == 3:
        a, b = (known.get(v) for v in ins.args[1:])
        if a is None or b is None:
            return None
        lo, hi = min(a[0], b[0]), max(a[1], b[1])
    else:
        return None
    return (lo, hi) if -(1 << 63) <= lo <= hi < (1 << 63) else None


_WIDTHS = {'bool': 1, 'i8': 1, 'u8': 1, 'f16': 2, 'bf16': 2,
           'i32': 4, 'f32': 4, 'i64': 8, 'f64': 8}


def workspace_access(ins, known, capacity, vector_bytes=None):
    """Bound workspace-only operations; mixed input/packed accesses stay unknown.

    Predicates may reduce accesses but never shrink the proven upper bound.
    Scalar workspace addresses are bytes; packed FP32 addresses are elements.
    """
    op = ins.op
    if op == 'workspace_load':
        index, unit, width = 0, 1, _WIDTHS.get(ins.result.dtype)
    elif op == 'workspace_store':
        index, unit, width = 0, 1, _WIDTHS.get(ins.args[1].dtype)
    elif op == 'pack_store':
        width = _WIDTHS.get(ins.args[1].dtype)
        index, unit = 0, width
    elif op == 'pack_store4':
        index, unit, width = 0, 4, 16
    elif op in ('pack_store16bytes', 'pack_store8halfs'):
        index, unit, width = 0, 1, 16
    elif op in ('arm_load_i8', 'arm_load_f16', 'arm_load_bf16'):
        index, unit, width = 1, 1, vector_bytes
    elif op in ('arm_f64_panel_load', 'arm_f64_panel_store'):
        index, unit, width = 1, 8, vector_bytes
    elif op in ('arm_workspace_load', 'arm_workspace_load_i32',
                'arm_workspace_store', 'arm_workspace_store_i32'):
        index, unit = 1, 4
        width = 4 if 'load' in op and ins.attrs.get('splat') else vector_bytes
    else:
        return None
    if width is None or unit is None:
        return None
    bounds = known.get(ins.args[index])
    if bounds is None:
        return None
    start, stop = bounds[0] * unit, bounds[1] * unit + width
    if op in ('arm_f64_panel_load', 'arm_f64_panel_store') and 'vnum' in ins.attrs:
        from .sve_fp64_codegen import panel_vnum
        offset = panel_vnum(ins) * vector_bytes
        start, stop = start + offset, stop + offset
    if not 0 <= start <= stop <= capacity or stop > (1 << 63) - 1:
        return None
    return ByteRange(start, stop)


def workspace_overwrite(ins, known, capacity, vector_bytes=None, predicate_prefixes=None):
    """Prove bytes written on every execution, never a may-access bounding box.

    Dynamic addresses and unknown predicates cannot kill old contents. For
    recognized b32 prefix predicates only the guaranteed active prefix is used.
    """
    if ins.op in ('arm_workspace_store', 'arm_workspace_store_i32'):
        prefix = (predicate_prefixes or {}).get(ins.args[0])
        if prefix is None or not prefix:
            return None
        address = known.get(ins.args[1])
        width = prefix
        unit = 4
    elif ins.op in ('workspace_store', 'pack_store', 'pack_store4',
                    'pack_store16bytes', 'pack_store8halfs'):
        address = known.get(ins.args[0])
        unit = (4 if ins.op == 'pack_store4' else
                _WIDTHS.get(ins.args[1].dtype) if ins.op == 'pack_store' else 1)
        span = workspace_access(ins, known, capacity, vector_bytes)
        if span is None:
            return None
        width = span.stop - span.start
    else:
        return None
    if address is None or address[0] != address[1] or unit is None:
        return None
    start = address[0] * unit
    stop = start + width
    if not 0 <= start < stop <= capacity or stop > (1 << 63) - 1:
        return None
    return ByteRange(start, stop)
