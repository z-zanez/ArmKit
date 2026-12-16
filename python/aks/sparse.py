"""CSR products composed from checked indexed axes and segmented sums."""

from .ir import Tensor
from .source_memory import is_reference
from .types import DType, MatchDim

__all__ = ['csr_spmv', 'csr_spmm']


def _product(values, columns, offsets, right, rank):
    if any(not isinstance(t,Tensor) or is_reference(t) for t in (values,columns,offsets,right)):
        raise TypeError('CSR products require tensor values')
    if len(values.shape) != 1 or len(columns.shape) != 1 or len(right.shape) != rank:
        raise ValueError('CSR values/columns must be vectors and the dense operand must have the requested rank')
    if columns.dtype != DType.I32 or offsets.dtype != DType.I32:
        raise TypeError('CSR columns and offsets must be INT32')
    if values.dtype != right.dtype or values.dtype == DType.BOOL:
        raise TypeError('CSR values and dense operand must have matching numeric dtypes')
    a,b = values.shape[0],columns.shape[0]
    if type(a) is int and type(b) is int and a != b:
        raise ValueError('CSR values and columns must have equal lengths')
    extent = a if a == b else MatchDim(a,b)
    values,columns = values.reshape(extent),columns.reshape(extent)
    selected = right.take(columns,axis=0).cast(values.dtype.accumulator)
    scale = values.cast(values.dtype.accumulator)
    if rank == 2: scale = scale.reshape(extent,1)
    return (scale*selected).segment_sum(offsets,axis=0)


def csr_spmv(values, columns, offsets, vector):
    """CSR @ vector; duplicate columns accumulate in their stored order."""
    return _product(values,columns,offsets,vector,1)


def csr_spmm(values, columns, offsets, matrix):
    """CSR @ dense matrix, with matrix-accumulator output precision."""
    return _product(values,columns,offsets,matrix,2)
