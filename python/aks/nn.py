"""Composable neural-network expressions, not opaque kernels or autodiff."""

import math

from .ir import Tensor
from .convolution import conv1d, conv2d, conv3d, conv1d_backward, conv2d_backward, conv3d_backward
from .convolution import conv_transpose1d, conv_transpose2d, conv_transpose3d

__all__ = ['softmax', 'log_softmax', 'softmax_backward', 'log_softmax_backward',
           'layer_norm', 'layer_norm_backward', 'rms_norm', 'rms_norm_backward',
           'conv1d', 'conv2d', 'conv3d', 'conv1d_backward', 'conv2d_backward', 'conv3d_backward',
           'conv_transpose1d', 'conv_transpose2d', 'conv_transpose3d']


def _floating(x):
    if not isinstance(x, Tensor) or not x.dtype.floating:
        raise TypeError('normalization requires a floating Tensor')
    return x.cast(x.dtype.accumulator)


def _axis(x, axis):
    if type(axis) is not int or not -len(x.shape) <= axis < len(x.shape):
        raise ValueError('normalization axis out of range')
    return axis % len(x.shape)


def _pair(x, gradient):
    a, b = _floating(x), _floating(gradient)
    if x.type != gradient.type: raise ValueError('gradient must match input shape and dtype')
    return a, b


def softmax(x, axis=-1, *, order='ordered'):
    """Stable softmax, accumulating half inputs in FP32; output matches x."""
    value = _floating(x)
    axis = _axis(x, axis)
    exponent = (value - value.max(axis, keepdims=True)).exp()
    return (exponent / exponent.sum(axis, keepdims=True, order=order)).cast(x.dtype)


def log_softmax(x, axis=-1, *, order='ordered'):
    value = _floating(x)
    axis = _axis(x, axis)
    centered = value - value.max(axis, keepdims=True)
    return (centered - centered.exp().sum(axis, keepdims=True, order=order).log()).cast(x.dtype)


def softmax_backward(output, gradient, axis=-1, *, order='ordered'):
    value, grad = _pair(output, gradient)
    axis = _axis(output, axis)
    return (value * (grad - (grad * value).sum(axis, keepdims=True, order=order))).cast(gradient.dtype)


def log_softmax_backward(output, gradient, axis=-1, *, order='ordered'):
    value, grad = _pair(output, gradient)
    axis = _axis(output, axis)
    return (grad - value.exp() * grad.sum(axis, keepdims=True, order=order)).cast(gradient.dtype)


def _geometry(x, normalized_ndim):
    if type(normalized_ndim) is not int or not 1 <= normalized_ndim <= len(x.shape):
        raise ValueError('normalized_ndim must select one or more trailing dimensions')
    start = len(x.shape) - normalized_ndim
    shape = x.shape[start:]
    if any(type(n) is not int or n < 1 for n in shape):
        raise ValueError('normalized dimensions must be concrete and nonempty')
    return tuple(range(start, len(x.shape))), shape, math.prod(shape)


def _sum(x, axes, order):
    if order not in ('ordered', 'reassociated'): raise ValueError('invalid normalization reduction order')
    for axis in axes: x = x.sum(axis, keepdims=True, order=order)
    return x


def _affine(parameter, shape, dtype):
    if not isinstance(parameter, Tensor) or parameter.shape != shape or not parameter.dtype.floating:
        raise ValueError('affine parameters must be floating tensors matching normalized dimensions')
    if parameter.dtype.accumulator != dtype:
        raise TypeError('affine parameter accumulator precision must match input')
    return parameter.cast(dtype)


def _epsilon(eps, dtype):
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be a finite positive number')
    if dtype.value == 'f32' and not 2**-149 <= eps <= (2 - 2**-23) * 2**127:
        raise ValueError('eps must be representable as positive finite FP32')
    return eps


def _statistic(value, x, axes):
    shape = tuple(1 if i in axes else size for i, size in enumerate(x.shape))
    if not isinstance(value, Tensor) or value.shape != shape or value.dtype != x.dtype.accumulator:
        raise ValueError('saved statistics must have keepdims shape and accumulator dtype')
    return value


def _parameter_gradient(value, axes, shape, order):
    return _sum(value, tuple(range(axes[0])), order).reshape(shape)


def layer_norm(x, weight=None, bias=None, *, normalized_ndim=1, eps=1e-5, order='ordered'):
    """Return (output, mean, reciprocal_std); stats retain accumulator precision."""
    value = _floating(x)
    axes, shape, count = _geometry(x, normalized_ndim)
    mean = _sum(value, axes, order) / count
    centered = value - mean
    rstd = 1 / (_sum(centered * centered, axes, order) / count + _epsilon(eps, value.dtype)).sqrt()
    output = centered * rstd
    if weight is not None: output = output * _affine(weight, shape, value.dtype)
    if bias is not None: output = output + _affine(bias, shape, value.dtype)
    return output.cast(x.dtype), mean, rstd


def layer_norm_backward(x, gradient, mean, rstd, weight=None, *, normalized_ndim=1, order='ordered'):
    """Return (dx, dweight, dbias); affine gradients retain accumulator precision."""
    value, grad = _pair(x, gradient)
    axes, shape, count = _geometry(x, normalized_ndim)
    normalized = (value - _statistic(mean, x, axes)) * _statistic(rstd, x, axes)
    scaled = grad if weight is None else grad * _affine(weight, shape, value.dtype)
    dx = (scaled - _sum(scaled, axes, order) / count -
          normalized * (_sum(scaled * normalized, axes, order) / count)) * rstd
    return (dx.cast(x.dtype), _parameter_gradient(grad * normalized, axes, shape, order),
            _parameter_gradient(grad, axes, shape, order))


def rms_norm(x, weight=None, *, normalized_ndim=1, eps=1e-5, order='ordered'):
    """Return (output, reciprocal_rms); stats retain accumulator precision."""
    value = _floating(x)
    axes, shape, count = _geometry(x, normalized_ndim)
    rrms = 1 / (_sum(value * value, axes, order) / count + _epsilon(eps, value.dtype)).sqrt()
    output = value * rrms
    if weight is not None: output = output * _affine(weight, shape, value.dtype)
    return output.cast(x.dtype), rrms


def rms_norm_backward(x, gradient, rrms, weight=None, *, normalized_ndim=1, order='ordered'):
    """Return (dx, dweight), with unit weight when no weight is supplied."""
    value, grad = _pair(x, gradient)
    axes, shape, count = _geometry(x, normalized_ndim)
    rrms = _statistic(rrms, x, axes)
    scaled = grad if weight is None else grad * _affine(weight, shape, value.dtype)
    dx = (scaled - value * rrms * rrms * (_sum(scaled * value, axes, order) / count)) * rrms
    return dx.cast(x.dtype), _parameter_gradient(grad * value * rrms, axes, shape, order)
