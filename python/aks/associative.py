"""User-defined associative reductions expanded into the shared tensor IR."""

from .integer import INTEGER_OPS
from .ir import Kernel, Tensor, arange, input_tensor, select
from .segmented import primitive
from .source_memory import is_reference
from .types import TensorType, broadcast_shape


_POINTWISE = INTEGER_OPS | frozenset({
    'constant', 'add', 'sub', 'mul', 'div', 'fma', 'lt', 'le', 'gt', 'ge', 'eq', 'ne',
    'logical_and', 'logical_or', 'logical_xor', 'logical_not', 'select', 'cast', 'bitcast',
    'abs', 'exp', 'log', 'sqrt', 'tanh', 'sin', 'cos', 'floor', 'ceil', 'trunc', 'round_even',
})


def _prepare(input, axis, combine_fn):
    from .frontend import KernelDefinition
    multiple = isinstance(input, tuple)
    values = input if multiple else (input,)
    if not values or any(not isinstance(v, Tensor) or is_reference(v) for v in values):
        raise TypeError('associative operations require a tensor or nonempty tuple of tensor values')
    shape = values[0].shape
    if any(v.shape != shape for v in values):
        raise ValueError('associative inputs must have identical shapes')
    if type(axis) is not int or not -len(shape) <= axis < len(shape):
        raise ValueError('associative axis out of range')
    axis %= len(shape)
    extent = shape[axis]
    if type(extent) is not int or not 0 <= extent <= 2147483647:
        raise ValueError('associative extent must be specialized and fit INT32')
    if not isinstance(combine_fn, KernelDefinition):
        raise TypeError('combine_fn must be a source function decorated with @kernel')
    parameters = tuple(input_tensor(f'combine_{side}_{i}', (), value.dtype)
                       for side in ('left', 'right') for i, value in enumerate(values))
    result = combine_fn(*parameters)
    outputs = result if isinstance(result, tuple) else (result,)
    if isinstance(result, tuple) != multiple or len(outputs) != len(values):
        raise TypeError('combine_fn must preserve the input tensor/tuple structure')
    if any(not isinstance(out, Tensor) or out.shape or out.dtype != value.dtype
           for out, value in zip(outputs, values)):
        raise TypeError('combine_fn must return scalar values with unchanged component dtypes')
    template = Kernel('associative_combine', outputs)
    if any(node not in parameters and node.op not in _POINTWISE for node in template.nodes):
        raise ValueError('combine_fn must contain only pure scalar elementwise operations')

    def combine(left, right):
        mapping = dict(zip(parameters, left + right))
        for node in template.nodes:
            if node in mapping:
                continue
            args = tuple(mapping[arg] for arg in node.args)
            dimensions = ()
            for arg in args:
                dimensions = broadcast_shape(dimensions, arg.shape)
            mapping[node] = Tensor(node.op, TensorType(dimensions, node.dtype), args,
                                   node.attrs, source=node.source)
        return tuple(mapping[out].broadcast_to(left[i].shape)
                     for i, out in enumerate(template.outputs))

    return values, axis, extent, multiple, combine


def _mask(indices, axis, rank):
    return indices.reshape((1,) * axis + indices.shape + (1,) * (rank - axis - 1))


def reduce(input, axis, combine_fn, keepdims=False):
    """Reduce adjacent ordered pairs with a pure associative @kernel combiner."""
    if type(keepdims) is not bool:
        raise TypeError('keepdims must be boolean')
    values, axis, extent, multiple, combine = _prepare(input, axis, combine_fn)
    if extent == 0:
        raise ValueError('custom reduction requires a nonempty axis (no implicit identity)')
    while extent > 1:
        positions = arange((extent + 1) // 2) * 2
        valid = positions + 1 < extent
        # The odd tail is carried unchanged. Every internal take index is in range.
        right_positions = select(valid, positions + 1, positions)
        left = tuple(primitive('take', v, positions, axis) for v in values)
        right = tuple(primitive('take', v, right_positions, axis) for v in values)
        combined = combine(left, right)
        mask = _mask(valid, axis, len(values[0].shape))
        values = tuple(select(mask, c, l) for c, l in zip(combined, left))
        extent = (extent + 1) // 2
    if not keepdims:
        values = tuple(v.squeeze(axis) for v in values)
    return values if multiple else values[0]


def associative_scan(input, axis, combine_fn, reverse=False):
    """Inclusive doubling scan; reverse visits elements in descending axis order."""
    if type(reverse) is not bool:
        raise TypeError('reverse must be boolean')
    values, axis, extent, multiple, combine = _prepare(input, axis, combine_fn)
    reverse_key = (slice(None),) * axis + (slice(None, None, -1),)
    if reverse:
        values = tuple(v[reverse_key] for v in values)
    positions = arange(extent)
    distance = 1
    while distance < extent:
        valid = positions >= distance
        preceding = select(valid, positions - distance, 0)
        left = tuple(primitive('take', v, preceding, axis) for v in values)
        combined = combine(left, values)
        mask = _mask(valid, axis, len(values[0].shape))
        values = tuple(select(mask, c, v) for c, v in zip(combined, values))
        distance *= 2
    if reverse:
        values = tuple(v[reverse_key] for v in values)
    return values if multiple else values[0]
