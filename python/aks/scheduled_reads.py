"""Bounded read capacity of scheduled IR, not physical traffic or latency."""
from dataclasses import dataclass

from .descriptor_facts import integer_bounds
from .preparation_demand import _fold


_BYTES = {'bool': 1, 'i8': 1, 'u8': 1, 'f16': 2, 'bf16': 2,
          'i32': 4, 'f32': 4, 'i64': 8, 'f64': 8}
_SCALAR = frozenset('constant stride cast select logical_not logical_and logical_or logical_xor '
    'bit_and bit_or bit_xor shift_left shift_right trunc_div maximum minimum exp log sqrt tanh sin cos abs '
    'floor ceil trunc round_even add sub mul div idiv rem lt gt le ge eq ne and or bf16_encode bf16_decode '
    'store workspace_store workspace_begin workspace_touch'.split())
_VECTOR = frozenset('column_export_guard za_zero za_write za_write_i32 mopa mopa_i8 mopa_f16 mopa_bf16 '
    'store_i32 store_byte store_bool store store_half store_bfloat workspace_store workspace_store_i32 '
    'scatter_store output_scatter_store predicate full_predicate lane_predicate lane_before any extract '
    'predicate_to_integer predicate_bytes predicate_halfs predicate_words za_read_vertical_i32 '
    'za_read_vertical_f32 zip_halfs za_read_i32 i32_to_f32 fexpa scale reinterpret_i32 reinterpret_f32 reinterpret_bf16 '
    'scalar_half_bits half_bits integer_and integer_bit_and integer_bit_or integer_bit_xor '
    'integer_trunc_div integer_shift_left integer_shift_right integer_uge shift_right_i32 cast '
    'half_round bfloat_round native_bfloat_pair bfloat_sticky_guard to_predicate logical_and logical_or logical_xor logical_not splat_i32 '
    'integer_select integer_lt integer_gt integer_le integer_ge integer_eq integer_ne integer_add '
    'integer_sub integer_mul splat horizontal_sum horizontal_tree_sum horizontal_sum_i32 '
    'horizontal_max horizontal_min horizontal_max_i32 horizontal_min_i32 maximum minimum fma '
    'za_read select lt gt le ge eq ne add sub mul div sqrt abs floor ceil trunc round_even index_i32'.split())


@dataclass(frozen=True)
class ReadDescriptor:
    strides: tuple
    itemsize: int

    @classmethod
    def of(cls, array):
        return cls(tuple(array.strides), array.itemsize)


def scheduled_read_capacity(program, inputs, outputs, *, target=None):
    """Upper bound requested read lanes in a bound computation body.

    Counts include repeated loop executions, vector tail capacity and scalar
    splats. Setup production is accounted for separately. Immutable descriptor
    branches are folded; unresolved branches contribute both arms, so the result
    is not bytes transferred, cache misses or a count of hardware instructions.
    Unknown control flow or memory operations make the whole result unknown.
    """
    if len(inputs) != len(program.kernel.inputs) or len(outputs) != len(program.kernel.outputs):
        return None
    bits = program.sve_bits or (max(target.sve_bits or 0, target.sme_bits or 0) if target is not None else None)
    if type(bits) is not int or bits <= 0 or bits % 32:
        return None
    if any(a.itemsize <= 0 or any(s % a.itemsize for s in a.strides) for a in (*inputs, *outputs)):
        return None
    strides = tuple(s // a.itemsize for a in (*inputs, *outputs) for s in a.strides)
    body, _ = _fold(program.body, strides=strides)
    remaining = [20000]

    def read_size(ins):
        op = ins.op
        if op in {'load', 'workspace_load', 'table_load'}:
            return _BYTES.get(getattr(ins.result, 'dtype', None))
        if op in {'arm_load_i8', 'arm_load_f16', 'arm_load_bf16', 'arm_source_words', 'arm_source_halfs'}:
            return bits // 8
        if op in {'arm_workspace_load', 'arm_workspace_load_i32', 'arm_packed_load'}:
            return 4 if ins.attrs.get('splat') else bits // 8
        if op in {'arm_half_load', 'arm_integer_load'}:
            # The packed fallback uses 32-bit lanes even for narrow inputs.
            return 4 if ins.attrs.get('splat') else bits // 8
        if op == 'arm_gather':
            width = _BYTES.get(ins.attrs.get('memory_storage', ins.attrs.get('storage')))
            return None if width is None else (bits // 32) * width
        return 0 if op in _SCALAR or (op.startswith('arm_') and op[4:] in _VECTOR) else None

    def visit(block, outer, ranges):
        definitions, total = dict(outer), 0
        for ins in block:
            remaining[0] -= 1
            if remaining[0] < 0:
                return None
            if ins.op in {'for', 'reduce', 'reduce_group'}:
                extent = ins.attrs.get('extent')
                if type(extent) is not int:
                    bounds = integer_bounds(extent, definitions, dict(enumerate(strides)), ranges)
                    extent = None if bounds is None else max(0, bounds[1])
                if extent is None or extent < 0:
                    return None
                if not extent:
                    continue
                local = dict(ranges)
                if 'iv' in ins.attrs:
                    local[ins.attrs['iv']] = (0, extent-1)
                nested = visit(ins.body, definitions, local)
                if nested is None:
                    return None
                total += extent * nested
            elif ins.body:
                if ins.op not in {'if', 'if_value', 'if_values', 'arm_tile', 'arm_stream'}:
                    return None
                nested = visit(ins.body, definitions, ranges)
                if nested is None:
                    return None
                total += nested
            else:
                size = read_size(ins)
                if size is None:
                    return None
                total += size
            if ins.result is not None and not ins.body:
                definitions[ins.result] = ins
        return total

    return visit(body, {}, {})
