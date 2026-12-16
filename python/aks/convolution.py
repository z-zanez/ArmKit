"""Channel-first cross-correlations composed from windows and matrix products."""

from .ir import Tensor, with_shape_checks
from .source_memory import is_reference
from .types import MatchDim, TransposedWindowDim, dimension_product, dimension_quotient


def _spatial(values, rank, name, *, padding=False):
    if type(values) is int: values = (values,) * rank
    if not isinstance(values, (tuple, list)) or len(values) != rank:
        raise ValueError(name + ' must contain one entry per spatial axis')
    result = []
    for value in values:
        if padding:
            pair = (value, value) if type(value) is int else value
            if not isinstance(pair, (tuple, list)) or len(pair) != 2 or any(type(v) is not int or v < 0 for v in pair):
                raise ValueError('padding entries must be nonnegative integers or pairs')
            result.append(tuple(pair))
        else:
            if type(value) is not int or value < 1: raise ValueError(name + ' entries must be positive integers')
            result.append(value)
    return tuple(result)


def _match(left, right):
    if type(left) is int and type(right) is int:
        if left != right: raise ValueError('convolution channel dimensions must match')
    return left if left == right else MatchDim(left, right)


def _windows(x, weight, rank, stride, padding, dilation, groups):
    if any(not isinstance(t, Tensor) or is_reference(t) for t in (x, weight)):
        raise TypeError('convolution requires tensor values')
    if len(x.shape) != rank+2 or len(weight.shape) != rank+2:
        raise ValueError('convolution requires channel-first input and output/input/spatial weights')
    if x.dtype != weight.dtype or x.dtype.value == 'bool':
        raise TypeError('convolution requires matching numeric input and weight dtypes')
    if type(groups) is not int or groups < 1: raise ValueError('groups must be a positive integer')
    strides = _spatial(stride, rank, 'stride')
    dilations = _spatial(dilation, rank, 'dilation')
    pads = _spatial(padding, rank, 'padding', padding=True)
    batch, outputs = x.shape[0], weight.shape[0]
    channels = _match(dimension_quotient(x.shape[1], groups), weight.shape[1])
    per_group = dimension_quotient(outputs, groups)
    sizes = weight.shape[2:]
    patches = x.reshape((batch, groups, channels) + x.shape[2:])
    for axis, (size, step, spacing, pad) in enumerate(zip(sizes,strides,dilations,pads), 3):
        patches = patches.window(axis,size,stride=step,dilation=spacing,padding=pad)
    spatial = patches.shape[3:3+rank]
    return patches, spatial, per_group


def _grouped_operands(patches, weight, spatial, per_group):
    batch, groups, channels = patches.shape[:3]
    rank, sizes = len(spatial), weight.shape[2:]
    m, k = dimension_product((batch,)+spatial), dimension_product((channels,)+sizes)
    order = (1,0) + tuple(range(3,3+rank)) + (2,) + tuple(range(3+rank,3+2*rank))
    left = patches.transpose(*order).reshape(groups,m,k)
    right = weight.reshape((groups,per_group,channels)+sizes)
    right = right.transpose(0,2,*range(3,3+rank),1).reshape(groups,k,per_group)
    return left, right


def _convolution(x, weight, bias, rank, stride, padding, dilation, groups):
    patches,spatial,per_group = _windows(x,weight,rank,stride,padding,dilation,groups)
    batch,outputs = x.shape[0],weight.shape[0]
    if rank == 2 and groups == 1 and x.dtype.value == 'f32':
        # Flatten spatial positions along N, so adjacent columns of the patch
        # matrix read adjacent image pixels. The weight matrix already has O,K order.
        k = dimension_product(weight.shape[1:])
        m = dimension_product((batch,) + spatial)
        columns = patches.transpose(2, 5, 6, 0, 3, 4, 1).reshape(k, m)
        product = weight.reshape(outputs, k) @ columns
        if bias is not None:
            if not isinstance(bias, Tensor) or is_reference(bias) or len(bias.shape) != 1 or bias.dtype != x.dtype:
                raise TypeError('convolution bias requires a rank-one tensor matching the output dtype')
            product = product + bias.reshape((_match(outputs, bias.shape[0]), 1))
        return product.reshape((outputs, batch) + spatial).transpose(1, 0, 2, 3)
    left,right = _grouped_operands(patches,weight,spatial,per_group)
    product = (left @ right).reshape((groups,batch)+spatial+(per_group,))
    result = product.transpose(1,0,rank+2,*range(2,rank+2)).reshape((batch,outputs)+spatial)
    if bias is not None:
        if not isinstance(bias, Tensor) or is_reference(bias) or len(bias.shape) != 1:
            raise TypeError('convolution bias must be a rank-one tensor value')
        if bias.dtype not in (x.dtype,result.dtype):
            raise TypeError('bias dtype must match the input or accumulator dtype')
        extent = _match(outputs,bias.shape[0])
        result = result + bias.cast(result.dtype).reshape((1,extent)+(1,)*rank)
    return result


def conv1d(x, weight, bias=None, *, stride=1, padding=0, dilation=1, groups=1):
    """NCL/OIL grouped cross-correlation, with matrix-accumulator output dtype."""
    return _convolution(x,weight,bias,1,stride,padding,dilation,groups)


def conv2d(x, weight, bias=None, *, stride=1, padding=0, dilation=1, groups=1):
    """NCHW/OIHW grouped cross-correlation, with matrix-accumulator output dtype."""
    return _convolution(x,weight,bias,2,stride,padding,dilation,groups)


def conv3d(x, weight, bias=None, *, stride=1, padding=0, dilation=1, groups=1):
    """NCDHW/OIDHW grouped cross-correlation, with matrix-accumulator output dtype."""
    return _convolution(x,weight,bias,3,stride,padding,dilation,groups)


def _transposed_convolution(x,weight,bias,rank,stride,padding,output_padding,dilation,groups):
    if any(not isinstance(t,Tensor) or is_reference(t) for t in (x,weight)):
        raise TypeError('transposed convolution requires tensor values')
    if len(x.shape) != rank+2 or len(weight.shape) != rank+2:
        raise ValueError('transposed convolution requires channel-first input and input/output/spatial weights')
    if x.dtype != weight.dtype or x.dtype.value == 'bool':
        raise TypeError('transposed convolution requires matching numeric dtypes')
    if type(groups) is not int or groups < 1: raise ValueError('groups must be a positive integer')
    strides,dilations = _spatial(stride,rank,'stride'),_spatial(dilation,rank,'dilation')
    pads = _spatial(padding,rank,'padding',padding=True)
    if type(output_padding) is int: output_padding = (output_padding,)*rank
    if not isinstance(output_padding,(tuple,list)) or len(output_padding) != rank:
        raise ValueError('output_padding must contain one entry per spatial axis')
    full,spatial = [],[]
    for extent,size,step,spacing,pad,extra in zip(x.shape[2:],weight.shape[2:],strides,dilations,pads,output_padding):
        for destination,before,after,amount in ((full,0,0,0),(spatial,*pad,extra)):
            dimension = TransposedWindowDim(extent,size,step,spacing,before,after,amount)
            destination.append(dimension.resolve({}) if type(extent) is int and type(size) is int else dimension)
    batch = x.shape[0]
    channels = dimension_quotient(_match(x.shape[1],weight.shape[0]),groups)
    per_group,sizes = weight.shape[1],weight.shape[2:]
    outputs = dimension_product((groups,per_group))
    positions = dimension_product((batch,)+x.shape[2:])
    left = x.reshape((batch,groups,channels)+x.shape[2:])
    left = left.transpose(1,0,*range(3,rank+3),2).reshape(groups,positions,channels)
    right = weight.reshape(groups,channels,dimension_product((per_group,)+sizes))
    patches = (left @ right).reshape((groups,batch)+x.shape[2:]+(per_group,)+sizes)
    result = patches.transpose(1,0,rank+2,*range(2,rank+2),*range(rank+3,2*rank+3))
    # Fold the unpadded extent first, then crop/pad. This also handles output
    # padding >= stride (allowed when dilation is larger) without changing fold.
    for i in reversed(range(rank)):
        result = result.fold(i+3,full[i],stride=strides[i],dilation=dilations[i])
    result = result.reshape((batch,outputs)+tuple(full))
    for i,extra in enumerate(output_padding,2):
        if extra: result = result.window(i,1,padding=(0,extra)).squeeze(-1)
    result = result[(slice(None),slice(None))+tuple(slice(a,-b if b else None) for a,b in pads)]
    result = result.reshape((batch,outputs)+tuple(spatial))
    if bias is not None:
        if not isinstance(bias,Tensor) or is_reference(bias) or len(bias.shape) != 1:
            raise TypeError('transposed convolution bias must be a rank-one tensor value')
        if bias.dtype not in (x.dtype,result.dtype):
            raise TypeError('bias dtype must match input or accumulator dtype')
        result = result+bias.cast(result.dtype).reshape((1,_match(outputs,bias.shape[0]))+(1,)*rank)
    return result


def conv_transpose1d(x,weight,bias=None,*,stride=1,padding=0,output_padding=0,dilation=1,groups=1):
    """NCL/IOL transposed cross-correlation with accumulator-precision output."""
    return _transposed_convolution(x,weight,bias,1,stride,padding,output_padding,dilation,groups)


def conv_transpose2d(x,weight,bias=None,*,stride=1,padding=0,output_padding=0,dilation=1,groups=1):
    """NCHW/IOHW transposed cross-correlation with accumulator-precision output."""
    return _transposed_convolution(x,weight,bias,2,stride,padding,output_padding,dilation,groups)


def conv_transpose3d(x,weight,bias=None,*,stride=1,padding=0,output_padding=0,dilation=1,groups=1):
    """NCDHW/IODHW transposed cross-correlation with accumulator-precision output."""
    return _transposed_convolution(x,weight,bias,3,stride,padding,output_padding,dilation,groups)


def _backward(x,weight,gradient,rank,stride,padding,dilation,groups):
    patches,spatial,per_group = _windows(x,weight,rank,stride,padding,dilation,groups)
    left,right = _grouped_operands(patches,weight,spatial,per_group)
    if not x.dtype.floating: raise TypeError('convolution backward requires floating inputs')
    if (not isinstance(gradient,Tensor) or is_reference(gradient) or
            gradient.dtype != x.dtype.accumulator or len(gradient.shape) != rank+2):
        raise TypeError('gradient must have the forward output rank and accumulator dtype')
    batch,outputs,channels = x.shape[0],weight.shape[0],patches.shape[2]
    expected = (batch,outputs)+spatial
    if any(type(a) is int and type(b) is int and a != b for a,b in zip(gradient.shape,expected)):
        raise ValueError('convolution gradient shape must match the forward output')
    checked = gradient.reshape(tuple(_match(a,b) for a,b in zip(gradient.shape,expected)))
    grad = checked.reshape((batch,groups,per_group)+spatial)
    grad = grad.transpose(1,0,*range(3,rank+3),2).reshape(groups,left.shape[1],per_group)
    sizes = weight.shape[2:]
    patch_gradient = (grad @ right.cast(gradient.dtype).transpose(0,2,1)).reshape(
        (groups,batch)+spatial+(channels,)+sizes)
    order = (1,0)+tuple(range(3,3+rank))+(2,)+tuple(range(3+rank,3+2*rank))
    dx = patch_gradient.transpose(*(order.index(i) for i in range(len(order))))
    window = patches
    while window.op == 'window':
        axis = window.attr('axis')
        dx = dx.fold(axis,window.args[0].shape[axis],stride=window.attr('stride'),
                     dilation=window.attr('dilation'),padding=window.attr('padding'))
        window = window.args[0]
    dx = dx.reshape(x.shape).cast(x.dtype)
    dw = (left.cast(gradient.dtype).transpose(0,2,1) @ grad).reshape((groups,channels)+sizes+(per_group,))
    dw = dw.transpose(0,rank+2,1,*range(2,rank+2)).reshape(weight.shape)
    db = checked
    for axis in reversed(range(2,rank+2)): db = db.sum(axis)
    db = db.sum(0)
    return tuple(with_shape_checks(value,left,right,checked) for value in (dx,dw,db))


def conv1d_backward(x,weight,gradient,*,stride=1,padding=0,dilation=1,groups=1):
    """Return dx in input dtype and dweight/dbias in accumulator precision."""
    return _backward(x,weight,gradient,1,stride,padding,dilation,groups)


def conv2d_backward(x,weight,gradient,*,stride=1,padding=0,dilation=1,groups=1):
    """Return dx in input dtype and dweight/dbias in accumulator precision."""
    return _backward(x,weight,gradient,2,stride,padding,dilation,groups)


def conv3d_backward(x,weight,gradient,*,stride=1,padding=0,dilation=1,groups=1):
    """Return dx in input dtype and dweight/dbias in accumulator precision."""
    return _backward(x,weight,gradient,3,stride,padding,dilation,groups)
