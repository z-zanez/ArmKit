"""Real matrix factorizations composed from ordinary tensor/control-flow IR."""

from .assertions import after, assertion
from .control_flow import for_loop
from .ir import Tensor, as_tensor, select
from .source_memory import is_reference
from .types import MatchDim, dimension_minimum


def _matrix(a, *, square=False):
    if not isinstance(a,Tensor) or is_reference(a) or not a.dtype.floating:
        raise TypeError('factorization requires a floating tensor value')
    if len(a.shape) < 2: raise ValueError('factorization requires at least two axes')
    if square:
        m,n = a.shape[-2:]
        if type(m) is int and type(n) is int and m != n:
            raise ValueError('Cholesky requires a square matrix')
        size = m if m == n else MatchDim(m,n)
        a = a.reshape(a.shape[:-2]+(size,size))
    return a.cast(a.dtype.accumulator)


def _transpose(a):
    rank = len(a.shape)
    return a.transpose(*range(rank-2),rank-1,rank-2)


def _require(predicate, message):
    invalid = (~predicate).cast('i32')
    for _ in predicate.shape: invalid = invalid.max(-1)
    return assertion(as_tensor(0,'i32'),invalid <= 0,message,'aks.linalg')


def _finite_token(a):
    limit = float.fromhex('0x1.fffffep+127' if a.dtype.value == 'f32' else '0x1.fffffffffffffp+1023')
    return _require(a.abs() <= limit,'factorization requires finite values and finite results')


def _finite(a):
    return after(_finite_token(a),a)


def cholesky(a, *, upper=False):
    """Return L (or U) in accumulator precision, checking positive pivots."""
    if type(upper) is not bool: raise TypeError('upper must be a compile-time boolean')
    a = _matrix(a,square=True)
    if upper: a = _transpose(a)
    positions = a.indices(-1)
    a = _finite(select(positions.expand_dims(-1) >= positions,a,0))
    initial = as_tensor(0,a.dtype).broadcast_to(a.shape)

    def step(i, factor, matrix):
        positions = matrix.indices(-1)
        row = factor.take(i,axis=-2)
        residual = matrix.take(i,axis=-1)-(factor*row.expand_dims(-2)).sum(-1)
        pivot = residual.take(i,axis=-1)
        pivot = after(_require(pivot > 0,'Cholesky requires positive pivots'),pivot)
        root = pivot.sqrt()
        column = select(positions.eq(i),root.expand_dims(-1),residual/root.expand_dims(-1))
        active = positions.eq(i) & (positions.expand_dims(-1) >= i)
        return select(active,column.expand_dims(-1),factor)

    result = _finite(for_loop(a.extent(-1),initial,step,captures=(a,)))
    return _transpose(result) if upper else result


def lu_factor(a):
    """Return packed LU and zero-based row-swap pivots, with partial pivoting."""
    a = _finite(_matrix(a))
    k = dimension_minimum(*a.shape[-2:])
    pivots = as_tensor(0,'i32').broadcast_to(a.shape[:-2]+(k,))
    iterations = select(a.extent(-2)<a.extent(-1),a.extent(-2),a.extent(-1))

    def step(i, matrix, swaps):
        rows,cols = matrix.indices(-2),matrix.indices(-1)
        column = matrix.take(i,axis=-1)
        magnitude = select(rows>=i,column.abs(),-1)
        largest = magnitude.max(-1,keepdims=True)
        pivot = select(magnitude.eq(largest),rows,2147483647).min(-1)
        pivot_mask = rows.eq(pivot.expand_dims(-1)).expand_dims(-1)
        pivot_row = select(pivot_mask,matrix,0).sum(-2)
        current_row = matrix.take(i,axis=-2)
        swapped = select(rows.eq(i).expand_dims(-1),pivot_row.expand_dims(-2),
                         select(pivot_mask,current_row.expand_dims(-2),matrix))
        diagonal = pivot_row.take(i,axis=-1)
        diagonal = after(_require(diagonal.ne(0),'LU factorization encountered a zero pivot'),diagonal)
        multipliers = select(rows>i,swapped.take(i,axis=-1)/diagonal.expand_dims(-1),0)
        updated = swapped-multipliers.expand_dims(-1)*pivot_row.expand_dims(-2)
        matrix = select((rows>i).expand_dims(-1) & (cols>i),updated,
                        select((rows>i).expand_dims(-1) & cols.eq(i),multipliers.expand_dims(-1),swapped))
        swaps = select(swaps.indices(-1).eq(i),pivot.expand_dims(-1),swaps)
        return matrix,swaps

    packed,pivots = for_loop(iterations,(a,pivots),step)
    # A caller requesting only pivots must still observe numerical failures.
    token = _finite_token(packed)
    return after(token,packed),after(token,pivots)


def qr(a, *, mode='reduced'):
    """Return real Householder Q,R; reduced mode avoids an M-by-M Q workspace."""
    if type(mode) is not str or mode not in ('reduced','complete'):
        raise ValueError('QR mode must be reduced or complete')
    a = _finite(_matrix(a))
    batch,m,n = a.shape[:-2],a.shape[-2],a.shape[-1]
    k = dimension_minimum(m,n)
    vectors = as_tensor(0,a.dtype).broadcast_to(batch+(m,k))
    iterations = select(a.extent(-2)<a.extent(-1),a.extent(-2),a.extent(-1))

    def factor_step(i, matrix, reflectors):
        rows,cols = matrix.indices(-2),matrix.indices(-1)
        column = select(rows>=i,matrix.take(i,axis=-1),0)
        # Normalize before squaring to avoid unnecessary norm overflow/underflow.
        scale = column.abs().max(-1)
        scaled = column/select(scale>0,scale,1).expand_dims(-1)
        norm = (scaled*scaled).sum(-1).sqrt()
        sign = select(scaled.take(i,axis=-1)>=0,as_tensor(1,matrix.dtype),-1)
        alpha = -sign*norm
        vector = scaled-select(rows.eq(i),alpha.expand_dims(-1),0)
        length = (vector*vector).sum(-1).sqrt()
        vector = vector/select(length>0,length,1).expand_dims(-1)
        projection = (vector.expand_dims(-1)*matrix).sum(-2)
        updated = matrix-2*vector.expand_dims(-1)*projection.expand_dims(-2)
        updated = select(cols.eq(i) & (rows>i).expand_dims(-1),0,updated)
        updated = select(cols.eq(i) & rows.eq(i).expand_dims(-1),(alpha*scale).expand_dims(-1).expand_dims(-1),updated)
        matrix = select(cols>=i,updated,matrix)
        reflectors = select(reflectors.indices(-1).eq(i),vector.expand_dims(-1),reflectors)
        return matrix,reflectors

    r,vectors = for_loop(iterations,(a,vectors),factor_step)
    columns = m if mode == 'complete' else k
    q = as_tensor(0,a.dtype).broadcast_to(batch+(m,columns))
    q = q.indices(-2).expand_dims(-1).eq(q.indices(-1)).cast(a.dtype).broadcast_to(q.shape)

    def form_q(iteration, result, reflectors):
        i = reflectors.extent(-1)-1-iteration
        vector = reflectors.take(i,axis=-1)
        projection = (vector.expand_dims(-1)*result).sum(-2)
        return result-2*vector.expand_dims(-1)*projection.expand_dims(-2)

    q = for_loop(iterations,q,form_q,captures=(vectors,))
    if mode == 'reduced': r = r.take(vectors.indices(-1),axis=-2)
    token = after(_finite_token(q),_finite_token(r))
    return after(token,q),after(token,r)
