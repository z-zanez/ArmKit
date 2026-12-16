"""Checked indexed axes and contiguous segmented reductions."""

import math

from .types import DType, TensorType


def primitive(operation, source, indices, axis):
    from .ir import Tensor
    from .source_memory import is_reference
    if any(not isinstance(t,Tensor) or is_reference(t) for t in (source,indices)):
        raise TypeError('indexed-axis operations require tensor values')
    if type(axis) is not int or not -len(source.shape) <= axis < len(source.shape):
        raise ValueError('indexed-axis operation axis out of range')
    if indices.dtype != DType.I32: raise TypeError('indices and offsets must be INT32')
    axis %= len(source.shape)
    if operation == 'take':
        shape = source.shape[:axis]+indices.shape+source.shape[axis+1:]
        dtype = source.dtype
    elif operation == 'segment_sum':
        if source.dtype == DType.BOOL: raise TypeError('segment_sum requires numeric values')
        if len(indices.shape) != 1: raise ValueError('segment offsets must be rank one')
        if indices.shape[0] == 0: raise ValueError('segment offsets must include at least the initial zero')
        shape = source.shape[:axis]+indices[:-1].shape+source.shape[axis+1:]
        dtype = source.dtype.accumulator
    else:
        raise ValueError('unknown indexed-axis operation')
    return Tensor(operation,TensorType(shape,dtype),(source,indices),(('axis',axis),))


def bounds_check(operation, source, indices, axis):
    from .ir import Tensor
    value = primitive(operation,source,indices,axis)
    return Tensor('bounds_check',TensorType((),DType.BOOL),(source,indices),
                  (('operation',operation),('axis',value.attr('axis'))))


def _index_progression(node):
    if node.op == 'arange':
        return node.attr('start'), node.attr('step')
    if node.op not in {'add', 'mul', 'sub'} or node.dtype != DType.I32:
        return None
    vector, literal = node.args
    if vector.op == 'constant' and node.op != 'sub':
        vector, literal = literal, vector
    if literal.op != 'constant' or literal.shape or literal.dtype != DType.I32:
        return None
    progression = _index_progression(vector)
    if progression is None:
        return None
    first, stride = progression
    constant = literal.attr('value')
    if node.op == 'mul':
        first, stride = first * constant, stride * constant
    else:
        first += constant if node.op == 'add' else -constant
    last = first + (vector.shape[0] - 1) * stride
    if min(first, last) < -(2**31) or max(first, last) >= 2**31:
        return None
    return first, stride


def repeated_chunk_view(source, indices, axis):
    """Map (i // group) * width + i % width to a repeated contiguous slice."""
    if (indices.op != 'add' or len(indices.shape) != 1 or
            not all(type(n) is int for n in source.shape + indices.shape)):
        return None
    base, lane = indices.args
    if base.op != 'mul':
        base, lane = lane, base
    if base.op != 'mul' or lane.op != 'modulo':
        return None
    block, scale = base.args
    if block.op != 'floor_div':
        block, scale = scale, block
    if block.op != 'floor_div':
        return None
    index, length = block.args
    other, period = lane.args
    if (index != other or index.op != 'arange' or index.attr('start') != 0
            or index.attr('step') != 1 or any(x.op != 'constant' or x.shape
                                               for x in (length, scale, period))):
        return None
    count = indices.shape[0]
    group, width = length.attr('value'), scale.attr('value')
    if (not 0 < count <= 2**31 or width != period.attr('value') or not 0 < width < group
            or group % width or count % group or count // group * width != source.shape[axis]):
        return None
    prefix, suffix = source.shape[:axis], source.shape[axis + 1:]
    groups = count // group
    chunks = source.reshape(*prefix, groups, 1, width, *suffix)
    repeated = chunks.broadcast_to((*prefix, groups, group // width, width, *suffix))
    return repeated.reshape(*prefix, count, *suffix)


def _regular_take(source, indices, axis):
    """Lower a generated index sequence to a slice or a repeated axis view."""
    repeats = 1
    sequence = indices
    if indices.op == 'floor_div':
        sequence, divisor = indices.args
        if divisor.op != 'constant' or divisor.shape:
            return None
        repeats = divisor.attr('value')
    if (len(sequence.shape) != 1 or repeats < 1
            or not all(type(n) is int for n in source.shape + sequence.shape)):
        return None
    count = sequence.shape[0]
    progression = _index_progression(sequence)
    if not count or progression is None:
        return None
    start, step = progression
    if step <= 0 or start < 0:
        return None
    last = start + (count - 1) * step
    if last >= 2**31 or last // repeats >= source.shape[axis]:
        return None
    if repeats == 1:
        if start == 0 and step == 1 and count == source.shape[axis]:
            return source
        if (source.op == 'reshape' and axis == len(source.shape) - 1
                and source.args[0].shape and source.args[0].shape[-1] == step
                and all(type(n) is int for n in source.args[0].shape)
                and start < step and count * step == source.shape[axis]):
            origin = source.args[0]
            field = origin[(slice(None),) * (len(origin.shape) - 1) + (start,)]
            shape = (*source.shape[:axis], count)
            return field if field.shape == shape else field.reshape(*shape)
        return source[(slice(None),) * axis + (slice(start, last + 1, step),)]
    if step != 1 or start != 0 or count != repeats * source.shape[axis]:
        return None
    prefix, suffix = source.shape[:axis+1], source.shape[axis+1:]
    expanded = source.reshape(*prefix, 1, *suffix).broadcast_to((*prefix, repeats, *suffix))
    return expanded.reshape(*prefix[:-1], count, *suffix)


def checked(operation, source, indices, axis):
    from .assertions import after, assertion
    from .ir import as_tensor
    value = primitive(operation,source,indices,axis)
    if operation == 'take':
        selected = value.attr('axis')
        view = _regular_take(source, indices, selected)
        if view is not None:
            return view
        from .static_indices import in_bounds
        if in_bounds(indices, source.shape[selected]):
            return value
    message = ('indices must be nonnegative and within the selected axis' if operation == 'take' else
               'offsets must start at zero, be nondecreasing, and end at the selected axis length')
    token = assertion(as_tensor(0,'i32'),bounds_check(operation,source,indices,axis),message,operation)
    return after(token,value)


def lower_check(lowerer, node, body):
    from .lowering import Instruction
    source,indexed = node.args
    length = source.shape[node.attr('axis')]
    operation = node.attr('operation')
    position,acc,result = lowerer.value('i64'),lowerer.value('bool'),lowerer.value('bool')
    inner = []
    def read(where, output):
        return lowerer.cast(output,lowerer.expression(indexed,where,output,{}),'i64')
    if operation == 'take':
        coordinates = lowerer.unravel(indexed.shape,position,inner)
        index = read(coordinates,inner)
        low = lowerer.emit(inner,'ge','bool',index,lowerer.const(inner,0))
        high = lowerer.emit(inner,'lt','bool',index,lowerer.const(inner,length))
        valid = lowerer.emit(inner,'and','bool',low,high)
        extent,initial = math.prod(indexed.shape),True
    else:
        first = read((lowerer.const(body,0),),body)
        last = read((lowerer.const(body,indexed.shape[0]-1),),body)
        initial = lowerer.emit(body,'and','bool',
            lowerer.emit(body,'eq','bool',first,lowerer.const(body,0)),
            lowerer.emit(body,'eq','bool',last,lowerer.const(body,length)))
        start = read((position,),inner)
        end = read((lowerer.emit(inner,'add','i64',position,lowerer.const(inner,1)),),inner)
        low = lowerer.emit(inner,'ge','bool',start,lowerer.const(inner,0))
        ordered = lowerer.emit(inner,'ge','bool',end,start)
        high = lowerer.emit(inner,'le','bool',end,lowerer.const(inner,length))
        valid = lowerer.emit(inner,'and','bool',low,lowerer.emit(inner,'and','bool',ordered,high))
        extent = indexed.shape[0]-1
    update = lowerer.emit(inner,'and','bool',acc,valid)
    body.append(Instruction('reduce',result,(update,),{'iv':position,'acc':acc,'extent':extent,'initial':initial},inner))
    return result


def lower_value(lowerer, node, indices, body):
    from .lowering import Instruction
    source,indexed = node.args
    axis,dtype = node.attr('axis'),node.dtype.value
    if node.op == 'take':
        from .static_indices import in_bounds
        rank = len(indexed.shape)
        selected = lowerer.cast(body,lowerer.expression(indexed,indices[axis:axis+rank],body,{}),'i64')
        coordinates = indices[:axis]+(selected,)+indices[axis+rank:]
        if in_bounds(indexed, source.shape[axis]):
            return lowerer.expression(source,coordinates,body,{})
        valid = lowerer.emit(body,'and','bool',
            lowerer.emit(body,'ge','bool',selected,lowerer.const(body,0)),
            lowerer.emit(body,'lt','bool',selected,lowerer.const(body,source.shape[axis])))
        nested = []
        loaded = lowerer.expression(source,coordinates,nested,{})
        result = lowerer.value(dtype)
        zero = lowerer.const(body,False if dtype == 'bool' else 0,dtype)
        body.append(Instruction('if_value',result,(valid,loaded,zero),body=nested))
        return result
    start = lowerer.cast(body,lowerer.expression(indexed,(indices[axis],),body,{}),'i64')
    stop = lowerer.cast(body,lowerer.expression(indexed,
        (lowerer.emit(body,'add','i64',indices[axis],lowerer.const(body,1)),),body,{}),'i64')
    # Raw IR remains bounds-safe even if a caller omits the public validation wrapper.
    def clamp(value):
        zero,limit = lowerer.const(body,0),lowerer.const(body,source.shape[axis])
        low = lowerer.emit(body,'select','i64',lowerer.emit(body,'lt','bool',value,zero),zero,value)
        return lowerer.emit(body,'select','i64',lowerer.emit(body,'gt','bool',low,limit),limit,low)
    start,stop = clamp(start),clamp(stop)
    extent = lowerer.emit(body,'sub','i64',stop,start)
    position,acc,result = lowerer.value('i64'),lowerer.value(dtype),lowerer.value(dtype)
    inner = []
    offset = lowerer.emit(inner,'add','i64',start,position)
    coordinates = indices[:axis]+(offset,)+indices[axis+1:]
    term = lowerer.cast(inner,lowerer.expression(source,coordinates,inner,{}),dtype)
    update = lowerer.emit(inner,'add',dtype,acc,term)
    body.append(Instruction('reduce',result,(update,),{'iv':position,'acc':acc,'extent':extent},inner))
    return result


def interpret(node, args):
    import numpy as np
    source,indices = args
    axis = node.attr('axis')
    if node.op == 'bounds_check':
        if node.attr('operation') == 'take':
            return np.asarray(np.all((indices >= 0)&(indices < source.shape[axis])))
        return np.asarray(indices[0] == 0 and indices[-1] == source.shape[axis] and
                          np.all(indices[:-1] >= 0) and np.all(indices[:-1] <= indices[1:]) and
                          np.all(indices[1:] <= source.shape[axis]))
    result = np.zeros(node.shape,dtype=node.dtype.numpy_name)
    if node.op == 'take':
        rank = indices.ndim
        for coordinate in np.ndindex(node.shape):
            selected = int(indices[coordinate[axis:axis+rank]])
            if 0 <= selected < source.shape[axis]:
                result[coordinate] = source[coordinate[:axis]+(selected,)+coordinate[axis+rank:]]
    else:
        for coordinate in np.ndindex(node.shape):
            start,stop = (min(max(int(indices[coordinate[axis]+i]),0),source.shape[axis]) for i in (0,1))
            for selected in range(start,stop):
                term = source[coordinate[:axis]+(selected,)+coordinate[axis+1:]]
                with np.errstate(over='ignore',invalid='ignore'):
                    result[coordinate] = np.add(result[coordinate],term,dtype=node.dtype.numpy_name)
    return result
