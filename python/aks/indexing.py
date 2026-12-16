"""Basic indexing contracts shared by shape inference and coordinate lowering."""

from .types import SliceDim


def encode_index(key, rank):
    key = key if isinstance(key, tuple) else (key,)
    if sum(item is Ellipsis for item in key) > 1:
        raise IndexError('index permits only one ellipsis')
    consumed = sum(item is not None and item is not Ellipsis for item in key)
    if consumed > rank: raise IndexError('too many indices for tensor')
    expanded = []
    for item in key:
        if item is Ellipsis: expanded.extend([slice(None)] * (rank - consumed))
        else: expanded.append(item)
    if not any(item is Ellipsis for item in key): expanded.extend([slice(None)] * (rank - consumed))
    descriptors = []
    for item in expanded:
        if item is None: descriptors.append(('newaxis',))
        elif type(item) is int: descriptors.append(('integer', item))
        elif isinstance(item, slice):
            if any(x is not None and type(x) is not int for x in (item.start, item.stop, item.step)):
                raise TypeError('slice bounds and steps must be Python integers or None')
            step = 1 if item.step is None else item.step
            if step == 0: raise ValueError('slice step cannot be zero')
            descriptors.append(('slice', item.start, item.stop, step))
        else: raise TypeError('basic indexing accepts integers, slices, None and ellipsis; use gather for tensor indices')
    return tuple(descriptors)


def decode_index(descriptors):
    result = []
    for item in descriptors:
        if item == ('newaxis',) or item == ['newaxis']: result.append(None)
        elif len(item) == 2 and item[0] == 'integer' and type(item[1]) is int: result.append(item[1])
        elif len(item) == 4 and item[0] == 'slice': result.append(slice(*item[1:]))
        else: raise ValueError('invalid basic-index descriptor')
    return tuple(result)


def index_shape(shape, descriptors):
    result, axis = [], 0
    for item in descriptors:
        if item[0] == 'newaxis':
            result.append(1)
            continue
        extent = shape[axis]
        axis += 1
        if item[0] == 'integer':
            if type(extent) is int and not -extent <= item[1] < extent:
                raise IndexError('integer index out of bounds')
        elif type(extent) is int:
            result.append(len(range(*slice(*item[1:]).indices(extent))))
        elif item[1] is None and item[2] is None and abs(item[3]) == 1:
            result.append(extent)
        else:
            result.append(SliceDim(extent, *item[1:]))
    return tuple(result)


def index_map(shape, descriptors):
    """For each source axis return (output axis or None, origin, step)."""
    result, source_axis, output_axis = [], 0, 0
    for item in descriptors:
        if item[0] == 'newaxis':
            output_axis += 1
            continue
        extent = shape[source_axis]
        source_axis += 1
        if type(extent) is not int: raise ValueError('specialize dimensions before indexing lowering')
        if item[0] == 'integer':
            value = item[1] if item[1] >= 0 else extent + item[1]
            result.append((None, value, 0))
        else:
            start, stop, step = slice(*item[1:]).indices(extent)
            count = len(range(start, stop, step))
            if count < 2: step = 1
            if count == 0: start = 0
            result.append((output_axis, start, step))
            output_axis += 1
    return tuple(result)
