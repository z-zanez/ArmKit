"""Composable contractions and linear solves using shared language primitives."""

from .ir import Tensor, as_tensor, select
from .source_memory import is_reference
from .types import MatchDim, dimension_product, broadcast_shape
from .factorization import cholesky, lu_factor, qr

__all__ = ['tensordot', 'solve_triangular', 'cholesky', 'lu_factor', 'qr']


def _axes(values, rank):
    values = (values,) if type(values) is int else values
    if not isinstance(values, (tuple, list)):
        raise TypeError('contraction axes must be integers or lists/tuples of integers')
    if any(type(axis) is not int or not -rank <= axis < rank for axis in values):
        raise ValueError('contraction axis out of range')
    result = tuple(axis % rank for axis in values)
    if len(set(result)) != len(result): raise ValueError('duplicate contraction axis')
    return result


def tensordot(a, b, axes=2):
    """Contract paired axes; free A axes precede free B axes, accumulating as matmul."""
    if any(not isinstance(x, Tensor) or is_reference(x) for x in (a,b)):
        raise TypeError('tensordot requires tensor values, not buffer references')
    if a.dtype != b.dtype or a.dtype.value == 'bool':
        raise TypeError('tensordot requires matching numeric dtypes')
    if type(axes) is int:
        if not 0 <= axes <= min(len(a.shape), len(b.shape)):
            raise ValueError('contraction axis count out of range')
        left, right = tuple(range(len(a.shape)-axes,len(a.shape))), tuple(range(axes))
    else:
        if not isinstance(axes, (tuple,list)) or len(axes) != 2:
            raise TypeError('axes must be a count or a pair of axis lists')
        left, right = _axes(axes[0],len(a.shape)), _axes(axes[1],len(b.shape))
        if len(left) != len(right): raise ValueError('contraction axis lists must have the same length')
    dimensions = []
    for ai, bi in zip(left,right):
        ad, bd = a.shape[ai], b.shape[bi]
        if type(ad) is int and type(bd) is int and ad != bd:
            raise ValueError('contracted dimensions must match pairwise')
        dimensions.append(ad if ad == bd else MatchDim(ad,bd))
    free_a = tuple(i for i in range(len(a.shape)) if i not in left)
    free_b = tuple(i for i in range(len(b.shape)) if i not in right)
    shape_a, shape_b = tuple(a.shape[i] for i in free_a), tuple(b.shape[i] for i in free_b)
    m,n,k = dimension_product(shape_a), dimension_product(shape_b), dimension_product(dimensions)
    matrix_a = a.transpose(*(free_a+left)).reshape(m,k)
    matrix_b = b.transpose(*(right+free_b)).reshape(k,n)
    return (matrix_a @ matrix_b).reshape(shape_a+shape_b)


def solve_triangular(a, b, *, upper=False, transpose=False, unit_diagonal=False):
    """Solve op(A) X = B using ordered substitution and accumulator precision."""
    from .control_flow import for_loop
    if any(type(flag) is not bool for flag in (upper,transpose,unit_diagonal)):
        raise TypeError('triangular solve flags must be compile-time booleans')
    if any(not isinstance(t,Tensor) or is_reference(t) for t in (a,b)):
        raise TypeError('triangular solve requires tensor values')
    if len(a.shape) < 2 or not b.shape:
        raise ValueError('triangular solve requires a matrix and vector/matrix right-hand side')
    if a.dtype != b.dtype or not a.dtype.floating:
        raise TypeError('triangular solve requires matching floating dtypes')
    vector = len(b.shape) == 1
    if vector: b = b.expand_dims(-1)
    def match(left,right):
        if type(left) is int and type(right) is int:
            if left != right: raise ValueError('triangular solve requires square A and matching B rows')
            return left
        return left if left == right else MatchDim(left,right)
    n = match(match(a.shape[-2],a.shape[-1]),b.shape[-2])
    a = a.reshape(a.shape[:-2]+(n,n)).cast(a.dtype.accumulator)
    b = b.reshape(b.shape[:-2]+(n,b.shape[-1])).cast(b.dtype.accumulator)
    # Derived wrappers defer independent symbolic batch broadcasting to binding.
    def deferred(shape):
        return tuple(MatchDim(d,d) if isinstance(d,str) else d for d in shape)
    batch = broadcast_shape(deferred(a.shape[:-2]),deferred(b.shape[:-2]))
    a = a.broadcast_to(batch+(n,n))
    b = b.broadcast_to(batch+(n,b.shape[-1]))
    if transpose:
        rank = len(a.shape)
        a = a.transpose(*range(rank-2),rank-1,rank-2)
        upper = not upper
    initial = as_tensor(0,b.dtype).broadcast_to(b.shape)
    def step(iteration, state, matrix, right):
        coordinates = matrix.indices(-1)
        row = matrix.extent(-1)-1-iteration if upper else iteration
        coefficients = matrix.take(row,axis=-2)
        previous = coordinates > row if upper else coordinates < row
        coefficients = select(previous,coefficients,0)
        products = coefficients.expand_dims(-1)*state
        residual = right.take(row,axis=-2)-products.sum(-2, order='ordered')
        if not unit_diagonal:
            diagonal = matrix.take(row,axis=-2).take(row,axis=-1)
            residual = residual/diagonal.expand_dims(-1)
        return select(coordinates.eq(row).expand_dims(-1),residual.expand_dims(-2),state)
    result = for_loop(a.extent(-1),initial,step,captures=(a,b))
    return result.squeeze(-1) if vector else result
