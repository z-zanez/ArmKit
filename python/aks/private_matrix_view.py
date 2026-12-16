"""Preserve private affine slice addresses through matrix layout conversion."""
from dataclasses import dataclass, replace
import math

from .lowering import Instruction
from .masked_bounds import in_bounds
from .sve_reference import _increments, _safe_expression


@dataclass(frozen=True)
class PrivateMatrixView:
    source: object
    gather: object
    shape: tuple
    transposed: bool
    convert: bool
    offset: int | None = None
    paired: bool = False


def _static_view(driver, value, transposed, converted):
    from .access_analysis import AccessAnalysis
    from .ir import input_tensor
    if value.op != 'index':
        return None
    source, path = value, []
    while source not in driver.materialized:
        if source.op == 'after' and driver.completed_capture_effect(source.args[0]):
            source = source.args[1]
        elif source.op in {'index', 'transpose', 'reshape'}:
            path.append(source)
            source = source.args[0]
        else:
            return None
    if (source in driver.filling_materialized or source.dtype.value != 'f32'
            or driver.materialized[source][1] != 'f32'):
        return None
    shape = source.shape
    strides = tuple(math.prod(shape[axis+1:]) for axis in range(len(shape)))
    offset = 0
    for node in reversed(path):
        if node.op == 'reshape':
            if any(size != 1 and stride != math.prod(shape[axis+1:])
                   for axis, (size, stride) in enumerate(zip(shape, strides))):
                return None
            shape = node.shape
            strides = tuple(math.prod(shape[axis+1:]) for axis in range(len(shape)))
        else:
            expression = replace(node, args=(input_tensor('private_snapshot', shape, source.dtype),))
            view = AccessAnalysis().view(expression)
            if view is None:
                return None
            offset += view.offset((0,) * len(node.shape), strides)
            strides = tuple(view.stride(axis).evaluate(strides) for axis in range(len(node.shape)))
            shape = node.shape
    if strides == (1, shape[0]):
        shape, transposed = shape[::-1], not transposed
    elif strides != (shape[1], 1):
        return None
    if offset < 0 or offset + math.prod(shape) > math.prod(source.shape):
        return None
    return PrivateMatrixView(source, None, shape, transposed, converted, offset)


def plan(driver, operand, axis=None):
    if (not driver.region_vectorize or driver.resident_matrices
            or len(operand.shape) != 2 or min(operand.shape) <= 1
            or operand.dtype.value not in {'f32', 'f16', 'bf16'}
            or operand in driver.materialized or operand in driver.packing_once
            or operand in driver.packed_read_operands or operand in driver.compact_operands):
        return None
    value, transposed, converted = operand, False, False
    shape = operand.shape
    while value not in driver.materialized:
        if value.op == 'after' and driver.completed_capture_effect(value.args[0]):
            value = value.args[1]
        elif value.op == 'transpose' and value.attr('axes') == (1, 0):
            transposed = not transposed
            shape = shape[::-1]
            value = value.args[0]
        elif (value.op == 'cast' and not converted and operand.dtype.value in {'f16', 'bf16'}
              and value.dtype == operand.dtype and value.args[0].dtype.value == 'f32'):
            converted = True
            value = value.args[0]
        elif (value.op == 'reshape' and value.shape == shape and len(value.args[0].shape) == 1):
            value = value.args[0]
            break
        else:
            return _static_view(driver, value, transposed, converted)
    # A source-language reshape may preserve an ordering wrapper around the
    # flat gather itself, as well as around the two-dimensional result.
    while value.op == 'after' and driver.completed_capture_effect(value.args[0]):
        value = value.args[1]
    if (value in driver.materialized or value.op != 'gather' or len(value.shape) != 1
            or math.prod(shape) != value.shape[0]):
        return None
    source, indices, mask, fallback = value.args
    if (mask.op != 'constant' or mask.dtype.value != 'bool' or not mask.attr('value')
            or indices.shape != value.shape or _increments(driver).increment(indices, 0) != 1
            or not all(_safe_expression(driver, item) for item in (indices, fallback))):
        return None
    while source not in driver.materialized:
        if source.op == 'reshape':
            source = source.args[0]
        elif source.op == 'after' and driver.completed_capture_effect(source.args[0]):
            source = source.args[1]
        else:
            return None
    storage = driver.materialized[source][1]
    if storage == 'bf16' and operand.dtype.value == 'bf16' and not converted:
        # Dense adjacent BF16 lanes have the same word layout as a compact
        # pair panel when every row has even length and starts word-aligned.
        if (axis is None or transposed != (axis == 1) or shape[1] % 2
                or driver.materialized[source][0] % 4
                or source in driver.filling_materialized or source.dtype != value.dtype):
            return None
        return PrivateMatrixView(source, value, shape, transposed, converted, paired=True)
    if (source in driver.filling_materialized or storage != 'f32'
            or source.dtype != value.dtype
            or (not converted and operand.dtype != source.dtype)):
        return None
    return PrivateMatrixView(source, value, shape, transposed, converted)


def address(driver, view, body):
    """Return a tracked byte address; populate fallback storage only if needed."""
    if view.offset is not None:
        origin = driver.workspace_base(body, driver.materialized[view.source][0])
        return driver.emit(body, 'add', 'i64', origin, driver.const(body, view.offset * 4),
                           private_slice_address=True, private_slice_proven=True)
    gather = view.gather
    first = driver.cast(body, driver.expression(gather.args[1],
        (driver.const(body, 0),), body, {}), 'i64')
    if not view.paired and in_bounds(gather.args[1], gather.args[2], min(gather.args[0].shape[0], 2**31),
                 bindings=getattr(driver, 'reference_ranges', {})):
        origin = driver.workspace_base(body, driver.materialized[view.source][0])
        displacement = driver.binary(body, 'mul', first, driver.const(body, 4))
        return driver.emit(body, 'add', 'i64', origin, displacement,
                           private_slice_address=True, private_slice_proven=True)
    limit = min(gather.args[0].shape[0], 2**31) - math.prod(view.shape)
    low = driver.binary(body, 'ge', first, driver.const(body, 0), 'bool')
    high = driver.binary(body, 'le', first, driver.const(body, limit), 'bool')
    valid = driver.binary(body, 'and', low, high, 'bool')
    if view.paired:
        remainder = driver.emit(body, 'rem', 'i64', first, driver.const(body, 2))
        aligned = driver.emit(body, 'eq', 'bool', remainder, driver.const(body, 0))
        valid = driver.binary(body, 'and', valid, aligned, 'bool')
    origin = driver.workspace_base(body, driver.materialized[view.source][0])
    displacement = driver.emit(body, 'select', 'i64', valid, first, driver.const(body, 0))
    direct = driver.binary(body, 'add', origin,
                           driver.binary(body, 'mul', displacement, driver.const(body, 2 if view.paired else 4)))
    # This temporary has no graph users: its contents exist only on the slow arm.
    fallback = gather.reshape(view.shape)
    if view.paired:
        from .compact_snapshot import reserve
        reserve(driver, fallback)
    else:
        driver.reserve_materialized(fallback)
    slot = driver.materialized[fallback][0]
    try:
        if view.paired:
            from .lowering import Lowerer
            copy = Lowerer.copy_to_materialized(driver, replace(fallback), fallback)
        else:
            copy = driver.copy_to_materialized(replace(fallback), fallback)
    finally:
        del driver.materialized[fallback]
    missing = driver.emit(body, 'logical_not', 'bool', valid)
    body.append(Instruction('if', args=(missing,), attrs={'private_slice_fallback': True}, body=copy))
    saved = driver.workspace_base(body, slot)
    return driver.emit(body, 'select', 'i64', valid, direct, saved,
                       private_slice_address=True)


def fp32_base(driver, operand, axis, view, body):
    source = address(driver, view, body)
    if view.transposed == (axis == 0):
        return source
    from .region_transpose import transpose_addresses
    slot = driver.reserve_workspace(math.prod(view.shape) * 4)
    target = driver.workspace_base(body, slot)
    body.append(Instruction('workspace_begin', attrs={'buffer': slot}))
    body += transpose_addresses(driver, view.shape[::-1], source, target)
    return target


class PrivateOperand:
    """The non-transposing half-packing traversal reads contiguous source rows."""
    def __init__(self, driver, operand, view, source):
        self.driver, self.operand, self.view, self.source = driver, operand, view, source
        self.lanes = driver.lanes

    def emit(self, *args, **kwargs):
        return self.driver.emit(*args, **kwargs)

    def vector_expression(self, node, indices, axis, predicate, body, cache):
        driver, view = self.driver, self.view
        if view.transposed:
            indices, axis = indices[::-1], 1 - axis
        if axis != 1:
            raise ValueError('private matrix packing needs a contiguous source row')
        offset = driver.binary(body, 'add',
            driver.binary(body, 'mul', indices[0], driver.const(body, view.shape[1])), indices[1])
        offset = driver.binary(body, 'add', driver.emit(body, 'idiv', 'i64', self.source,
                                driver.const(body, 4)), offset)
        value = driver.emit(body, 'arm_workspace_load', 'vf32', predicate, offset, splat=False)
        if view.convert:
            value = driver.emit(body, 'arm_half_round' if self.operand.dtype.value == 'f16'
                                else 'arm_bfloat_round', 'vf32', predicate, value)
        return value
