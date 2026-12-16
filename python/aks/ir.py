"""Immutable, typed, acyclic tensor expressions and a portable JSON encoding."""

from dataclasses import dataclass, field, replace
from functools import cached_property
import hashlib
import json
import math

from .types import DType, TensorType, SliceDim, BroadcastDim, ProductDim, MatchDim, MinimumDim, QuotientDim, WindowDim, TransposedWindowDim, FoldDim, decode_dimension, resolve_dimension, derived_dimension, broadcast_shape, valid_name, serialize_value
from .indexing import encode_index, decode_index, index_shape
from .diagnostics import EMPTY_SOURCE, SourceInfo, current_source, diagnostic_scope, diagnose
from .integer import INTEGER_BINARY
from .region_validation import scoped_validation


@dataclass(frozen=True, eq=False)
class Tensor:
    op: str
    type: TensorType
    args: tuple = ()
    attrs: tuple = ()
    source: SourceInfo = field(default_factory=current_source, repr=False)

    def __post_init__(self):
        if not isinstance(self.source, SourceInfo): raise TypeError('tensor source must be SourceInfo')

    @property
    def shape(self):
        return self.type.shape

    @property
    def dtype(self):
        return self.type.dtype

    def attr(self, key):
        return dict(self.attrs)[key]

    def _binary(self, other, op, *, reverse=False):
        if op in INTEGER_BINARY and type(other) is bool:
            raise TypeError('integer operations require integer operands')
        left = self
        if (type(other) is float and self.dtype in {DType.I8, DType.U8, DType.I32}
                and op in {'add', 'sub', 'mul', 'div'}):
            left = self.cast(DType.F32)
        other = as_tensor(other, left.dtype)
        if left.dtype != other.dtype:
            raise TypeError("mixed dtypes require an explicit cast")
        if left.dtype == DType.BOOL:
            raise TypeError("arithmetic on bool is not supported")
        if op == "div" and not left.dtype.floating:
            raise TypeError("division requires floating operands")
        if op == 'pow' and left.dtype not in {DType.F32, DType.F64}:
            raise TypeError('power requires explicit FP32 or FP64 operands')
        if op in INTEGER_BINARY and left.dtype.floating:
            raise TypeError("integer operations require integer operands")
        dtype = DType.BOOL if op in {"lt", "gt", "le", "ge", "eq", "ne"} else left.dtype
        args = (other, left) if reverse else (left, other)
        return Tensor(op, TensorType(broadcast_shape(left.shape, other.shape), dtype), args)

    def __add__(self, other): return self._binary(other, "add")
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self._binary(other, "sub")
    def __rsub__(self, other): return self._binary(other, 'sub', reverse=True)
    def __mul__(self, other): return self._binary(other, "mul")
    def __rmul__(self, other): return self * other
    def fma(self, multiplier, addend):
        return fma(self, multiplier, addend)
    def __truediv__(self, other): return self._binary(other, "div")
    def __rtruediv__(self, other): return self._binary(other, 'div', reverse=True)
    def __pow__(self, other): return self._binary(other, 'pow')
    def __rpow__(self, other): return self._binary(other, 'pow', reverse=True)
    def __floordiv__(self, other): return self._binary(other, 'floor_div')
    def __rfloordiv__(self, other): return as_tensor(other, self.dtype) // self
    def __mod__(self, other): return self._binary(other, 'modulo')
    def __rmod__(self, other): return as_tensor(other, self.dtype) % self
    def __lshift__(self, other): return self._binary(other, 'shift_left')
    def __rlshift__(self, other): return as_tensor(other, self.dtype) << self
    def __rshift__(self, other): return self._binary(other, 'shift_right')
    def __rrshift__(self, other): return as_tensor(other, self.dtype) >> self
    def __lt__(self, other): return self._binary(other, "lt")
    def __gt__(self, other): return self._binary(other, "gt")
    def __le__(self, other): return self._binary(other, "le")
    def __ge__(self, other): return self._binary(other, "ge")
    # Graph nodes retain object equality/hash; source syntax maps ==/!= here.
    def eq(self, other):
        return ~(self ^ other) if self.dtype == DType.BOOL else self._binary(other, "eq")

    def ne(self, other):
        return self ^ other if self.dtype == DType.BOOL else self._binary(other, "ne")
    def __neg__(self): return 0 - self if self.dtype == DType.U8 else self * -1
    def _logical(self, other, op):
        if self.dtype != DType.BOOL:
            raise TypeError("logical operations require boolean operands")
        other = as_tensor(other, DType.BOOL)
        if other.dtype != DType.BOOL:
            raise TypeError("logical operations require boolean operands")
        return Tensor(op, TensorType(broadcast_shape(self.shape, other.shape), DType.BOOL), (self, other))

    def __and__(self, other): return self._logical(other, "logical_and") if self.dtype == DType.BOOL else self._binary(other, 'bit_and')
    def __rand__(self, other): return self & other
    def __or__(self, other): return self._logical(other, "logical_or") if self.dtype == DType.BOOL else self._binary(other, 'bit_or')
    def __ror__(self, other): return self | other
    def __xor__(self, other): return self._logical(other, "logical_xor") if self.dtype == DType.BOOL else self._binary(other, 'bit_xor')
    def __rxor__(self, other): return self ^ other
    def __invert__(self):
        if self.dtype.floating: raise TypeError("bitwise not requires integer or boolean input")
        return Tensor("logical_not" if self.dtype == DType.BOOL else 'bit_not', self.type, (self,))

    def gather(self, indices, *, mask=None, other=0):
        return gather(self, indices, mask=mask, other=other)

    def take(self, indices, axis=0):
        from .segmented import checked
        return checked('take',self,indices,axis)

    def segment_sum(self, offsets, axis=0):
        from .segmented import checked
        return checked('segment_sum',self,offsets,axis)

    def _axis_metadata(self, operation, axis):
        if type(axis) is not int or not -len(self.shape) <= axis < len(self.shape):
            raise ValueError('metadata axis out of range')
        axis %= len(self.shape)
        size = self.shape[axis]
        if type(size) is int and size > 2147483647:
            raise ValueError('axis metadata requires an extent that fits INT32')
        shape = () if operation == 'axis_extent' else (size,)
        return Tensor(operation,TensorType(shape,DType.I32),(self,),(('axis',axis),))

    def extent(self, axis):
        return self._axis_metadata('axis_extent',axis)

    def indices(self, axis):
        return self._axis_metadata('axis_indices',axis)

    def scatter(self, indices, values, *, mask=None, reduction="replace"):
        return scatter(self, indices, values, mask=mask, reduction=reduction)

    def __bool__(self):
        raise TypeError("symbolic tensor cannot control Python branching; use select")

    def cast(self, dtype, *, rounding=None, saturate=None):
        dtype = DType(dtype)
        conversion = self.dtype.floating and dtype in {DType.I8, DType.U8, DType.I32}
        attrs = ()
        if conversion:
            if rounding not in {"nearest_even", "trunc", "floor", "ceil"} or saturate is not True:
                raise ValueError("float-to-integer casts require explicit rounding and saturate=True")
            attrs = (("rounding", rounding), ("saturate", True))
        elif rounding is not None or saturate is not None:
            raise ValueError("rounding/saturate options apply only to float-to-integer conversion")
        if dtype == self.dtype:
            return self
        return Tensor("cast", TensorType(self.shape, dtype), (self,), attrs)

    def _unary(self, op):
        if not self.dtype.floating:
            raise TypeError(f"{op} requires floating input")
        return Tensor(op, self.type, (self,))

    def bitcast(self, dtype):
        dtype = DType(dtype)
        if DType.BOOL in {self.dtype, dtype}:
            raise TypeError('bitcast requires numeric storage types')
        if dtype == self.dtype:
            return self
        if {self.dtype, dtype} not in ({DType.F32, DType.I32}, {DType.I8, DType.U8}):
            raise TypeError('bitcast supports FP32/INT32 and INT8/UINT8 pairs')
        return Tensor('bitcast', TensorType(self.shape, dtype), (self,))

    def exp(self, *, approximation=None):
        if approximation is None:
            return self._unary('exp')
        if approximation not in {'nonpositive-table', 'nonpositive-linear'}:
            raise ValueError('unknown exp approximation')
        if self.dtype != DType.F32:
            raise TypeError('approximate exp requires explicit FP32 input')
        return Tensor('exp', self.type, (self,), (('approximation', approximation),))
    def log(self): return self._unary("log")
    def sqrt(self): return self._unary("sqrt")
    def floor(self): return self._rounding('floor')
    def ceil(self): return self._rounding('ceil')
    def trunc(self): return self._rounding('trunc')
    def round_even(self): return self._rounding('round_even')
    def _rounding(self, op):
        if self.dtype not in {DType.F32, DType.F64}:
            raise TypeError(op + ' requires explicit FP32 or FP64 input')
        return self._unary(op)
    def sin(self): return self._trigonometric('sin')
    def cos(self): return self._trigonometric('cos')
    def _trigonometric(self, op):
        if self.dtype not in {DType.F32, DType.F64}:
            raise TypeError(op + ' requires explicit FP32 or FP64 input')
        return self._unary(op)
    def abs(self):
        if self.dtype == DType.U8:
            return self
        if self.dtype in {DType.I8, DType.I32}:
            return select(self < 0, -self, self)
        return self._unary("abs")
    def __abs__(self): return self.abs()
    def tanh(self): return self._unary("tanh")
    def relu(self): return select(self > 0, self, 0)

    def sum(self, axis=-1, keepdims=False, *, order=None):
        if order is None:
            order = "reassociated" if self.dtype.floating else "ordered"
        if order not in {"ordered", "reassociated"}:
            raise ValueError("sum order must be ordered or reassociated")
        result = self._reduce("sum", axis, keepdims)
        if order == "ordered": return result
        return Tensor(result.op, result.type, result.args, result.attrs + (("order", order),))

    def max(self, axis=-1, keepdims=False):
        return self._reduce("max", axis, keepdims)

    def min(self, axis=-1, keepdims=False):
        return self._reduce("min", axis, keepdims)

    def argmax(self, axis=-1, keepdims=False):
        """Index of the first maximum, or first NaN, along a nonempty axis."""
        return self._reduce("argmax", axis, keepdims)

    def argmin(self, axis=-1, keepdims=False):
        """Index of the first minimum, or first NaN, along a nonempty axis."""
        return self._reduce("argmin", axis, keepdims)

    def topk(self, k, axis=-1, *, largest=True):
        """Sorted values and original INT32 indices; ties are stable, NaNs first."""
        if type(k) is not int or k < 0:
            raise ValueError("topk k must be a nonnegative integer")
        return self._order(k, axis, largest)

    def sort(self, axis=-1, *, descending=False):
        """Stable sorted values and original INT32 indices, with NaNs first."""
        return self._order(None, axis, descending)

    def _order(self, k, axis, descending):
        if type(axis) is not int or not -len(self.shape) <= axis < len(self.shape):
            raise ValueError("ordering axis out of range")
        if type(descending) is not bool: raise TypeError("ordering direction must be boolean")
        if self.dtype == DType.BOOL: raise TypeError("cast boolean input before ordering")
        if k is not None and (type(k) is not int or k < 0): raise ValueError("invalid ordering k")
        axis %= len(self.shape)
        extent = self.shape[axis]
        if type(extent) is int:
            if extent > 2147483647: raise ValueError("ordering extent exceeds INT32_MAX")
            if k is not None and k > extent: raise ValueError("topk k exceeds axis extent")
        shape = self.shape[:axis] + ((extent if k is None else k),) + self.shape[axis + 1:]
        attrs = (("axis", axis), ("k", k), ("descending", descending))
        return (Tensor("order_values", TensorType(shape, self.dtype), (self,), attrs),
                Tensor("order_indices", TensorType(shape, DType.I32), (self,), attrs))

    def cumsum(self, axis=-1, *, exclusive=False, reverse=False):
        if type(axis) is not int or not -len(self.shape) <= axis < len(self.shape):
            raise ValueError("scan axis out of range")
        if type(exclusive) is not bool or type(reverse) is not bool:
            raise TypeError("scan exclusive/reverse must be boolean")
        if self.dtype == DType.BOOL:
            raise TypeError("cast boolean input before scan")
        return Tensor("cumsum", TensorType(self.shape, self.dtype.accumulator), (self,),
                      (("axis", axis % len(self.shape)), ("exclusive", exclusive), ("reverse", reverse)))

    def _reduce(self, op, axis, keepdims):
        if type(axis) is not int or not -len(self.shape) <= axis < len(self.shape):
            raise ValueError("reduction axis out of range")
        if type(keepdims) is not bool:
            raise TypeError("keepdims must be boolean")
        if self.dtype == DType.BOOL:
            raise TypeError("cast boolean input before reduction")
        axis %= len(self.shape)
        shape = self.shape[:axis] + ((1,) if keepdims else ()) + self.shape[axis + 1:]
        dtype = self.dtype.accumulator if op == "sum" else self.dtype
        if op in {"argmax", "argmin"}:
            extent = self.shape[axis]
            if type(extent) is int and not 1 <= extent <= 2147483647:
                raise ValueError("indexed reduction extent must be in [1, INT32_MAX]")
            dtype = DType.I32
        return Tensor(op, TensorType(shape, dtype), (self,),
                      (("axis", axis), ("keepdims", keepdims)))

    def transpose(self, *axes):
        axes = axes or tuple(reversed(range(len(self.shape))))
        if any(type(x) is not int for x in axes) or sorted(axes) != list(range(len(self.shape))):
            raise ValueError("transpose axes must be a permutation")
        from .source_memory import is_reference
        return Tensor("buffer_transpose" if is_reference(self) else "transpose",
                      TensorType(tuple(self.shape[i] for i in axes), self.dtype),
                      (self,), (("axes", tuple(axes)),))

    @property
    def T(self):
        return self.transpose()

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if any(type(d) is int and d == -1 for d in shape):
            if sum(type(d) is int and d == -1 for d in shape) != 1:
                raise ValueError("reshape permits only one inferred dimension")
            known = tuple(d for d in shape if d != -1)
            TensorType(known, self.dtype)
            if not all(type(d) is int for d in self.shape + known):
                raise ValueError("inferred reshape dimensions require concrete shapes")
            size, divisor = math.prod(self.shape), math.prod(known)
            if divisor == 0 or size % divisor:
                raise ValueError("reshape inferred dimension is ambiguous or not integral")
            shape = tuple(size // divisor if d == -1 else d for d in shape)
        result = TensorType(shape, self.dtype)
        if all(type(d) is int for d in self.shape + result.shape):
            if math.prod(self.shape) != math.prod(result.shape):
                raise ValueError("reshape must preserve the number of elements")
        from .source_memory import is_reference
        return Tensor("buffer_reshape" if is_reference(self) else "reshape", result, (self,), (("shape", result.shape),))

    def expand_dims(self, axis):
        rank = len(self.shape) + 1
        if type(axis) is not int or not -rank <= axis < rank:
            raise ValueError("expand_dims axis out of range")
        axis %= rank
        return self.reshape(self.shape[:axis] + (1,) + self.shape[axis:])

    def window(self, axis, size, *, stride=1, dilation=1, padding=0):
        """Zero-padded sliding windows: replace axis by positions and append size."""
        from .source_memory import is_reference
        if is_reference(self): raise TypeError('window requires tensor values, not buffer references')
        if type(axis) is not int or not -len(self.shape) <= axis < len(self.shape):
            raise ValueError('window axis out of range')
        axis %= len(self.shape)
        if type(padding) is int: padding = (padding, padding)
        if not isinstance(padding, (tuple, list)) or len(padding) != 2:
            raise ValueError('window padding must be an integer or a pair')
        size = decode_dimension(size)
        expression = WindowDim(self.shape[axis], size, stride, dilation, *padding)
        extent = expression.resolve({}) if type(self.shape[axis]) is int and type(size) is int else expression
        shape = self.shape[:axis] + (extent,) + self.shape[axis+1:] + (size,)
        return Tensor('window', TensorType(shape, self.dtype), (self,),
                      (('axis',axis),('size',size),('stride',stride),('dilation',dilation),('padding',tuple(padding))))

    def squeeze(self, axis=None):
        if axis is None:
            return self.reshape(tuple(d for d in self.shape if d != 1))
        if type(axis) is not int or not -len(self.shape) <= axis < len(self.shape):
            raise ValueError("squeeze axis out of range")
        axis %= len(self.shape)
        if self.shape[axis] != 1:
            raise ValueError("squeeze requires a statically known singleton dimension")
        return self.reshape(self.shape[:axis] + self.shape[axis + 1:])

    def fold(self, axis, extent, *, stride=1, dilation=1, padding=0):
        """Sum the final window axis into extent, in ascending window-offset order."""
        from .source_memory import is_reference
        if is_reference(self) or self.dtype == DType.BOOL:
            raise TypeError('fold requires numeric tensor values')
        rank = len(self.shape)-1
        if type(axis) is not int or not -rank <= axis < rank:
            raise ValueError('fold axis must select a position axis, not the final window axis')
        axis %= rank
        if type(padding) is int: padding = (padding,padding)
        if not isinstance(padding,(tuple,list)) or len(padding) != 2:
            raise ValueError('fold padding must be an integer or a pair')
        extent = decode_dimension(extent)
        expression = FoldDim(extent,self.shape[axis],self.shape[-1],stride,dilation,*padding)
        dimension = expression.resolve({}) if all(type(d) is int for d in (extent,self.shape[axis],self.shape[-1])) else expression
        shape = self.shape[:axis]+(dimension,)+self.shape[axis+1:-1]
        return Tensor('fold',TensorType(shape,self.dtype.accumulator),(self,),
                      (('axis',axis),('extent',extent),('stride',stride),('dilation',dilation),('padding',tuple(padding))))

    def broadcast_to(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        result = TensorType(shape, self.dtype)
        padded = (1,) * (len(result.shape) - len(self.shape)) + self.shape
        if len(self.shape) > len(result.shape) or any(
            source != target and source != 1 and not (derived_dimension(source) or derived_dimension(target))
            for source, target in zip(padded, result.shape)
        ):
            raise ValueError("broadcast_to cannot reduce rank or change non-singleton dimensions")
        from .source_memory import is_reference
        return Tensor("buffer_broadcast_to" if is_reference(self) else "broadcast_to", result, (self,), (("shape", result.shape),))

    def __getitem__(self, key):
        if isinstance(key, Tensor) or (isinstance(key, tuple) and any(isinstance(part, Tensor) for part in key)):
            from .source_indexing import read
            return read(self, key)
        descriptors = encode_index(key, len(self.shape))
        shape = index_shape(self.shape, descriptors)
        from .source_memory import is_reference
        return Tensor("buffer_index" if is_reference(self) else "index", TensorType(shape, self.dtype),
                      (self,), (("index", descriptors),))

    def updated(self, index, value):
        """Return a value with a leading-axis slice replaced; input is immutable."""
        from .source_indexing import updated
        return updated(self, index, value)

    def __matmul__(self, other):
        if not isinstance(other, Tensor) or len(self.shape) < 2 or len(other.shape) < 2:
            raise ValueError("matmul requires two tensors of rank at least two")
        if self.shape[-1] != other.shape[-2] and not (derived_dimension(self.shape[-1]) or derived_dimension(other.shape[-2])):
            raise ValueError("matmul reduction dimensions must match")
        if self.dtype != other.dtype or self.dtype == DType.BOOL:
            raise TypeError("matmul requires matching numeric dtypes")
        batch = broadcast_shape(self.shape[:-2], other.shape[:-2])
        op = "batched_matmul" if batch else "matmul"
        return Tensor(op, TensorType(batch + (self.shape[-2], other.shape[-1]), self.dtype.accumulator),
                      (self, other))


def as_tensor(value, dtype):
    if isinstance(value, Tensor):
        return value
    dtype = DType(dtype)
    if type(value) not in {bool, int, float} or not math.isfinite(value):
        raise ValueError("scalar constants must be finite Python numbers")
    if dtype == DType.BOOL:
        if type(value) is not bool:
            raise TypeError("boolean constants must be bool")
    elif not dtype.floating:
        lo, hi = {DType.I8: (-128, 127), DType.U8: (0, 255),
                  DType.I32: (-2147483648, 2147483647)}[dtype]
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f"constant does not fit {dtype.value}")
    else:
        limit = {DType.F16: 65504., DType.BF16: 3.3895313892515355e38,
                 DType.F32: 3.4028234663852886e38, DType.F64: 1.7976931348623157e308}[dtype]
        if abs(value) > limit:
            raise ValueError(f"constant does not fit {dtype.value}")
        value = float(value)
    return Tensor("constant", TensorType((), dtype), attrs=(("value", value),))


def arange(start, stop=None, step=1):
    """A generated INT32 index vector with static Python range bounds."""
    if stop is None: start, stop = 0, start
    if any(type(value) is not int for value in (start, stop, step)):
        raise TypeError('arange bounds and step must be compile-time integers')
    if step == 0: raise ValueError('arange step must be nonzero')
    if not -(2**31) <= start < 2**31 or not -(2**31) <= step < 2**31:
        raise ValueError('arange start and step must fit INT32')
    values = range(start, stop, step)
    length = len(values)
    if length and not -(2**31) <= values[-1] < 2**31:
        raise ValueError('arange values must fit INT32')
    return Tensor('arange', TensorType((length,), DType.I32),
                  attrs=(('start', start), ('stop', stop), ('step', step)))


def input_tensor(name, shape, dtype="f32"):
    if not valid_name(name):
        raise ValueError("input name must be an identifier")
    tensor_type = TensorType(shape, dtype)
    if any(derived_dimension(dim) for dim in tensor_type.shape):
        raise ValueError("input shapes require integer extents or independent symbols")
    return Tensor("input", tensor_type, attrs=(("name", name),))


def region_input(name, shape, dtype='f32', *, reference=False):
    """Internal parameters inherit derived shapes from checked region captures."""
    if not valid_name(name): raise ValueError('input name must be an identifier')
    return Tensor('buffer_input' if reference else 'input',TensorType(shape,dtype),attrs=(('name',name),))


def gather(source, indices, *, mask=None, other=0):
    """Read a rank-one source; masked or out-of-bounds indices return other."""
    if not isinstance(source, Tensor) or len(source.shape) != 1:
        raise ValueError("gather source must be a rank-one tensor")
    if not isinstance(indices, Tensor) or indices.dtype != DType.I32:
        raise TypeError("gather indices must be INT32 tensors")
    mask = as_tensor(True if mask is None else mask, DType.BOOL)
    if mask.dtype != DType.BOOL: raise TypeError("gather mask must be boolean")
    if source.dtype == DType.BOOL and type(other) is int and other == 0:
        other = False
    other = as_tensor(other, source.dtype)
    if other.dtype != source.dtype: raise TypeError("gather fallback must match source dtype")
    shape = broadcast_shape(indices.shape, broadcast_shape(mask.shape, other.shape))
    return Tensor("gather", TensorType(shape, source.dtype), (source, indices, mask, other))


def scatter(base, indices, values, *, mask=None, reduction="replace"):
    """Return base with masked indexed updates, ordered in logical row-major order."""
    if not isinstance(base, Tensor) or len(base.shape) != 1:
        raise ValueError("scatter base must be a rank-one tensor")
    if not isinstance(indices, Tensor) or indices.dtype != DType.I32:
        raise TypeError("scatter indices must be INT32 tensors")
    if reduction not in {"replace", "add", "max", "min"}:
        raise ValueError("scatter reduction must be replace, add, max or min")
    if base.dtype == DType.BOOL and reduction != "replace":
        raise TypeError("boolean scatter supports replace only")
    values = as_tensor(values, base.dtype)
    mask = as_tensor(True if mask is None else mask, DType.BOOL)
    if values.dtype != base.dtype: raise TypeError("scatter values must match base dtype")
    if mask.dtype != DType.BOOL: raise TypeError("scatter mask must be boolean")
    broadcast_shape(indices.shape, broadcast_shape(values.shape, mask.shape))
    return Tensor("scatter", base.type, (base, indices, values, mask), (("reduction", reduction),))


def block_scaled_matmul(a, b, a_scale, b_scale, *, block):
    """INT8 partial products scaled independently per (M, N, K) block."""
    if not all(isinstance(x, Tensor) for x in (a, b, a_scale, b_scale)):
        raise TypeError("block-scaled matmul requires four tensor operands")
    if len(a.shape) != 2 or len(b.shape) != 2:
        raise ValueError("block-scaled matmul requires rank-2 matrix inputs")
    product = a @ b
    if a.dtype != DType.I8:
        raise TypeError("block-scaled matmul requires signed INT8 matrix inputs")
    block = tuple(block)
    if len(block) != 3 or any(type(size) is not int or size <= 0 for size in block):
        raise ValueError("block must contain positive M, N, K extents")
    bm, bn, bk = block
    expected = ((a.shape[0], bm, a.shape[1], bk), (b.shape[0], bk, b.shape[1], bn))
    for scale, (first, first_block, second, second_block) in zip((a_scale, b_scale), expected):
        if scale.dtype != DType.F32 or len(scale.shape) != 2:
            raise TypeError("block scales must be rank-2 FP32 tensors")
        for actual, extent, size in zip(scale.shape, (first, second), (first_block, second_block)):
            if type(actual) is int and type(extent) is int and actual != (extent + size - 1) // size:
                raise ValueError("block scale shape does not cover the matrix blocks")
    return Tensor("block_scaled_matmul", TensorType(product.shape, DType.F32),
                  (a, b, a_scale, b_scale), (("block", block),))


def select(condition, yes, no):
    if not isinstance(condition, Tensor) or condition.dtype != DType.BOOL:
        raise TypeError("select condition must be a boolean tensor")
    if not isinstance(yes, Tensor) and not isinstance(no, Tensor):
        raise TypeError("select requires at least one typed branch")
    dtype = yes.dtype if isinstance(yes, Tensor) else no.dtype
    yes, no = as_tensor(yes, dtype), as_tensor(no, dtype)
    if yes.dtype != no.dtype:
        raise TypeError("select branches must have matching dtypes")
    shape = broadcast_shape(condition.shape, broadcast_shape(yes.shape, no.shape))
    while True:
        predicate = condition
        if predicate.op == "after":
            token, predicate = predicate.args
            if predicate.op != "logical_not":
                break
            inner = predicate.args[0]
            # The inner dependency still orders the read after the same effect.
            if inner.op != "after" or inner.args[0] is not token:
                break
        elif predicate.op != "logical_not":
            break
        condition = predicate.args[0]
        yes, no = no, yes
    return Tensor("select", TensorType(shape, dtype), (condition, yes, no))


def fma(a, b, c):
    """Compute a*b+c with one rounding, without contracting ordinary arithmetic."""
    prototype = next((value for value in (a, b, c) if isinstance(value, Tensor)), None)
    if prototype is None or prototype.dtype not in {DType.F32, DType.F64}:
        raise TypeError('fma requires an FP32 or FP64 tensor operand')
    operands = tuple(as_tensor(value, prototype.dtype) for value in (a, b, c))
    if any(value.dtype != prototype.dtype for value in operands):
        raise TypeError('mixed fma dtypes require an explicit cast')
    shape = broadcast_shape(broadcast_shape(operands[0].shape, operands[1].shape), operands[2].shape)
    return Tensor('fma', TensorType(shape, prototype.dtype), operands)


def _rebuild(op, args, attrs, dtype):
    """Reconstruct via public type rules; never trust serialized inferred types."""
    from .source_memory import MEMORY_OPS, is_reference
    from .reference_views import VIEW_OPS, rebuild_view
    if any(is_reference(arg) for arg in args) and op not in VIEW_OPS | MEMORY_OPS | {
            'axis_extent', 'axis_indices',
            'loop_result', 'conditional_result', 'while_result', 'shape_guard'}:
        raise TypeError('buffer references are not tensor values; use an explicit memory load')
    if op in VIEW_OPS: return rebuild_view(op, args, attrs)
    if op == 'buffer_input':
        return region_input(attrs['name'],attrs['shape'],dtype,reference=True)
    if op.startswith('memory_'):
        from .source_memory import rebuild_memory
        return rebuild_memory(op, args, attrs)
    if op in {'assertion', 'after'}:
        from .assertions import assertion, after
        if len(args) != 2: raise ValueError('effect arity mismatch')
        if op == 'after' and attrs: raise ValueError('effect dependency has no attributes')
        return assertion(*args, **attrs) if op == 'assertion' else after(*args)
    if op == "loop_result":
        from .control_flow import rebuild_loop
        return rebuild_loop(args, attrs)
    if op == 'conditional_result':
        from .control_flow import rebuild_conditional
        return rebuild_conditional(args, attrs)
    if op == 'while_result':
        from .control_flow import rebuild_while
        return rebuild_while(args, attrs)
    if op == 'shape_guard':
        if not args or is_reference(args[0]) or any(a.op not in {'input','buffer_input'} for a in args[1:]):
            raise TypeError('shape guards require a value and raw input metadata anchors')
        if set(attrs) != {'checks'} or not isinstance(attrs['checks'],(tuple,list)):
            raise ValueError('invalid shape guard checks')
        checks = []
        for shape in attrs['checks']:
            if not isinstance(shape,(tuple,list)): raise ValueError('invalid shape guard shape')
            dimensions = []
            for dim in TensorType(shape).shape:
                try: dim = resolve_dimension(dim,{})
                except KeyError: pass
                dimensions.append(dim)
            checks.append(tuple(dimensions))
        return Tensor('shape_guard',args[0].type,args,(('checks',tuple(dict.fromkeys(checks))),))
    if op in {'take','segment_sum','bounds_check'}:
        from .segmented import primitive, bounds_check
        expected = {'operation','axis'} if op == 'bounds_check' else {'axis'}
        if len(args) != 2 or set(attrs) != expected: raise ValueError('invalid indexed-axis operation')
        return (bounds_check(attrs['operation'],*args,attrs['axis']) if op == 'bounds_check' else
                primitive(op,*args,attrs['axis']))
    if op == "input": return region_input(attrs["name"], attrs["shape"], dtype)
    if op == "constant": return as_tensor(attrs["value"], dtype)
    if op == 'constant_table':
        from .constants import constant_table
        if args or set(attrs) != {'values'}: raise ValueError('invalid constant table encoding')
        return constant_table(attrs['values'],dtype)
    if op == 'arange':
        if args: raise ValueError('arange has no operands')
        return arange(attrs['start'], attrs['stop'], attrs['step'])
    if op in {"add", "sub", "mul", "div", "pow", "lt", "gt", "le", "ge", "eq", "ne"} | INTEGER_BINARY:
        if len(args) != 2: raise ValueError("binary arity mismatch")
        return args[0]._binary(args[1], op)
    if op in {"logical_and", "logical_or", "logical_xor"}:
        if len(args) != 2: raise ValueError("logical arity mismatch")
        return args[0]._logical(args[1], op)
    if op == "gather":
        if len(args) != 4: raise ValueError("gather arity mismatch")
        return gather(args[0], args[1], mask=args[2], other=args[3])
    if op == "scatter":
        if len(args) != 4: raise ValueError("scatter arity mismatch")
        return scatter(args[0], args[1], args[2], mask=args[3], reduction=attrs["reduction"])
    if op in {"matmul", "batched_matmul"}:
        if len(args) != 2: raise ValueError("matmul arity mismatch")
        result = args[0] @ args[1]
        if result.op != op: raise ValueError("matmul operation does not match operand ranks")
        return result
    if op == "block_scaled_matmul":
        if len(args) != 4: raise ValueError("block-scaled matmul arity mismatch")
        return block_scaled_matmul(*args, block=attrs["block"])
    if op == "select":
        if len(args) != 3: raise ValueError("select arity mismatch")
        return select(*args)
    if op == 'fma':
        if len(args) != 3 or attrs: raise ValueError('invalid fma operands or attributes')
        return fma(*args)
    if len(args) != 1: raise ValueError("unary arity mismatch")
    if op in {'axis_extent','axis_indices'}:
        if set(attrs) != {'axis'}: raise ValueError('invalid axis metadata attributes')
        return args[0]._axis_metadata(op,attrs['axis'])
    if op in {"logical_not", "bit_not"}:
        if (op == 'logical_not') != (args[0].dtype == DType.BOOL):
            raise TypeError('logical not requires bool; bitwise not requires integer input')
        return ~args[0]
    if op in {"order_values", "order_indices"}:
        return args[0]._order(attrs["k"], attrs["axis"], attrs["descending"])[op == "order_indices"]
    if op == "cast": return args[0].cast(dtype, rounding=attrs.get("rounding"), saturate=attrs.get("saturate"))
    if op == 'bitcast':
        if attrs: raise ValueError('bitcast does not accept conversion attributes')
        return args[0].bitcast(dtype)
    if op == "sum": return args[0].sum(attrs["axis"], attrs["keepdims"], order=attrs.get("order", "ordered"))
    if op == "cumsum": return args[0].cumsum(attrs["axis"], exclusive=attrs["exclusive"], reverse=attrs["reverse"])
    if op in {"max", "min", "argmax", "argmin"}: return args[0]._reduce(op, attrs["axis"], attrs["keepdims"])
    if op == "transpose": return args[0].transpose(*attrs["axes"])
    if op == "reshape": return args[0].reshape(attrs["shape"])
    if op == 'window':
        return args[0].window(attrs['axis'], attrs['size'], stride=attrs['stride'],
                              dilation=attrs['dilation'], padding=attrs['padding'])
    if op == 'fold':
        return args[0].fold(attrs['axis'],attrs['extent'],stride=attrs['stride'],
                            dilation=attrs['dilation'],padding=attrs['padding'])
    if op == "broadcast_to": return args[0].broadcast_to(attrs["shape"])
    if op == "index": return args[0][decode_index(attrs["index"])]
    if op in {'floor', 'ceil', 'trunc', 'round_even'}:
        if attrs: raise ValueError('rounding operations do not accept attributes')
        return args[0]._rounding(op)
    if op in {'sin', 'cos'}:
        if attrs: raise ValueError('trigonometric operations do not accept attributes')
        return args[0]._trigonometric(op)
    if op == 'exp':
        if 'direct_difference' not in attrs:
            return args[0].exp(**attrs)
        mode = attrs.get('approximation')
        if len(attrs) != 2 or mode != 'nonpositive-table' or attrs['direct_difference'] is not True:
            raise ValueError('direct difference requires table exp')
        node = args[0].exp(approximation=mode)
        return replace(node, attrs=node.attrs + (('direct_difference', True),))
    if op in {"log", "sqrt", "tanh", "abs"}: return args[0]._unary(op)
    raise ValueError(f"unknown IR operation: {op}")


def with_shape_checks(value, *templates):
    """Retain input metadata and deferred shape checks without evaluating templates."""
    graph = Kernel('shape_templates',templates)
    checks = tuple(dict.fromkeys(node.shape for node in graph.nodes))
    return _rebuild('shape_guard',(value,*graph.inputs),{'checks':checks},value.dtype)


def _immutable_attribute(value):
    if type(value) is tuple:
        return all(_immutable_attribute(item) for item in value)
    return type(value) in (str, int, float, bool, type(None), DType, SliceDim, BroadcastDim, ProductDim, MatchDim, MinimumDim, QuotientDim, WindowDim, TransposedWindowDim, FoldDim)


@dataclass(frozen=True, eq=False, init=False)
class Kernel:
    name: str
    outputs: tuple
    nodes: tuple
    inputs: tuple
    locations: tuple

    @scoped_validation
    def __init__(self, name, outputs, *, locations=None):
        if not valid_name(name):
            raise ValueError("kernel name must be an identifier")
        outputs = (outputs,) if isinstance(outputs, Tensor) else tuple(outputs)
        if not outputs:
            raise ValueError("kernel requires at least one output")
        nodes = []
        done, visiting = set(), set()

        def visit(node):
            if not isinstance(node, Tensor): raise TypeError("kernel outputs/operands must be tensors")
            if type(node.args) is not tuple or type(node.attrs) is not tuple or not _immutable_attribute(node.attrs):
                raise TypeError("IR operands and attributes must be immutable tuples")
            if node in visiting: raise ValueError("cycle in Tile IR")
            if node in done: return
            visiting.add(node)
            for arg in node.args: visit(arg)
            attrs = dict(node.attrs)
            if len(attrs) != len(node.attrs): raise ValueError("duplicate IR attributes")
            if node.op in {"input", "buffer_input", "constant"} and node.args: raise ValueError("leaf has operands")
            if node.op in {"input", "buffer_input"}: attrs["shape"] = node.shape
            checked = _rebuild(node.op, node.args, attrs, node.dtype)
            if node.type != checked.type or dict(node.attrs) != dict(checked.attrs):
                raise ValueError(f"invalid declared type/attributes for {node.op}")
            visiting.remove(node)
            done.add(node)
            nodes.append(node)

        for output in outputs:
            from .source_memory import is_reference
            if is_reference(output):
                raise TypeError('a buffer reference cannot be returned as a tensor output')
            visit(output)
        inputs = tuple(n for n in nodes if n.op in {"input", "buffer_input"})
        names = [n.attr("name") for n in inputs]
        if len(names) != len(set(names)):
            raise ValueError("distinct input nodes must have distinct names")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "nodes", tuple(nodes))
        object.__setattr__(self, "inputs", inputs)
        locations = current_source().locations if locations is None else locations
        SourceInfo(locations)
        object.__setattr__(self, 'locations', locations)

    @property
    def has_sources(self):
        return bool(self.locations or any(n.source for n in self.nodes))

    @property
    def source_map(self):
        from .diagnostics import encode_source_map
        return encode_source_map(self.locations, ((i, n.source) for i, n in enumerate(self.nodes) if n.source))

    @scoped_validation
    def with_sources(self, source_map):
        from .diagnostics import decode_source_map
        locations, entries = decode_source_map(source_map)
        sources = {}
        for index, source in entries:
            if index >= len(self.nodes): raise ValueError('invalid source node index')
            from .control_flow import _validated_region_sources
            node = self.nodes[index]
            available = {'loop_result': ('body',), 'while_result': ('condition', 'body'),
                         'conditional_result': ('true_body', 'false_body')}.get(node.op, ())
            for name, encoded in source.regions:
                if name not in available: raise ValueError('source refers to a nonexistent region')
                _validated_region_sources(node.attr(name), encoded)
            sources[index] = source
        mapping = {}
        for index, node in enumerate(self.nodes):
            mapping[node] = Tensor(node.op, node.type, tuple(mapping[a] for a in node.args), node.attrs,
                                   source=sources.get(index, EMPTY_SOURCE))
        return Kernel(self.name, tuple(mapping[n] for n in self.outputs), locations=locations)

    def to_dict(self, *, include_sources=True, compact=False):
        ids = {node: i for i, node in enumerate(self.nodes)}
        result = {"version": 1, "name": self.name,
                "nodes": [{"op": n.op, "type": n.type.to_dict(), "attrs": serialize_value(dict(n.attrs)),
                           "args": [ids[a] for a in n.args]} for n in self.nodes],
                "outputs": [ids[n] for n in self.outputs]}
        if include_sources and self.has_sources: result['source_map'] = self.source_map
        if compact:
            bodies, indices = [], {}
            for record in result['nodes']:
                fields = {'loop_result': ('body',), 'while_result': ('condition', 'body'),
                          'conditional_result': ('true_body', 'false_body')}.get(record['op'], ())
                for field in fields:
                    text = record['attrs'][field]
                    if text not in indices:
                        indices[text] = len(bodies)
                        bodies.append(json.loads(text))
                    record['attrs'][field] = {'region': indices[text]}
            result.update(version=2, regions=bodies)
        return result

    def to_json(self, *, include_sources=True, compact=False):
        return json.dumps(self.to_dict(include_sources=include_sources, compact=compact), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @cached_property
    def digest(self):
        return hashlib.sha256(self.to_json(include_sources=False).encode()).hexdigest()

    @cached_property
    def _has_standard_nodes(self):
        return type(self) is Kernel and all(type(node) is Tensor for node in self.nodes)

    @cached_property
    def _input_accesses(self):
        # Static ABI facts contain no buffers, handles or back-references.
        from .access import _derive_input_accesses
        return _derive_input_accesses(self)

    @cached_property
    def semantic_nodes(self):
        from .control_flow import regions
        result, seen = list(self.nodes), set()
        for node in self.nodes:
            if node.op not in {'loop_result', 'conditional_result', 'while_result'}: continue
            key = (node.op, node.args, tuple((name, value) for name, value in node.attrs if name != 'output_index'))
            if key not in seen:
                seen.add(key)
                for _, region in regions(node): result.extend(region.semantic_nodes)
        return tuple(result)

    @cached_property
    def is_concrete(self):
        return all(type(dim) is int for node in self.semantic_nodes
                   for shape in ((node.shape,)+node.attr('checks') if node.op == 'shape_guard' else (node.shape,))
                   for dim in shape)

    @classmethod
    @scoped_validation
    def from_json(cls, text):
        data = json.loads(text)
        if type(data['version']) is not int or data['version'] not in (1, 2):
            raise ValueError("unsupported Tile IR version")
        region_texts, used_regions = [], set()
        if data['version'] == 2:
            if type(data.get('regions')) is not list: raise TypeError('invalid Tile IR region table')
            for body in data['regions']:
                if type(body) is not dict: raise TypeError('invalid Tile IR region entry')
                encoded = json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False)
                from .control_flow import _validated_region
                _validated_region(encoded)
                region_texts.append(encoded)
        nodes = []
        for record in data["nodes"]:
            refs = record["args"]
            if any(type(i) is not int or not 0 <= i < len(nodes) for i in refs):
                raise ValueError("IR operands must refer to preceding nodes")
            encoded_attrs = record['attrs'].copy()
            if data['version'] == 2:
                fields = {'loop_result': ('body',), 'while_result': ('condition', 'body'),
                          'conditional_result': ('true_body', 'false_body')}.get(record['op'], ())
                for field in fields:
                    reference = encoded_attrs.get(field)
                    if type(reference) is not dict or set(reference) != {'region'}:
                        raise ValueError('invalid Tile IR region reference')
                    index = reference['region']
                    if type(index) is not int or not 0 <= index < len(region_texts):
                        raise ValueError('invalid Tile IR region index')
                    used_regions.add(index)
                    encoded_attrs[field] = region_texts[index]
            attrs = encoded_attrs.copy()
            ty = TensorType(**record["type"])
            if record["op"] in {"input", "buffer_input"}: attrs["shape"] = ty.shape
            if record["op"] in {"input", "buffer_input", "constant"} and refs:
                raise ValueError("IR leaf has operands")
            node = _rebuild(record["op"], tuple(nodes[i] for i in refs), attrs, ty.dtype)
            expected_attrs = serialize_value(dict(node.attrs))
            if node.type != ty or encoded_attrs != expected_attrs:
                raise ValueError("serialized type/attributes do not match inference")
            nodes.append(replace(node, source=EMPTY_SOURCE))
        if data['version'] == 2 and used_regions != set(range(len(region_texts))):
            raise ValueError('unused Tile IR region table entry')
        if any(type(i) is not int or not 0 <= i < len(nodes) for i in data["outputs"]):
            raise ValueError("invalid output node reference")
        result = cls(data["name"], tuple(nodes[i] for i in data["outputs"]), locations=())
        return result.with_sources(data['source_map']) if 'source_map' in data else result

    @diagnose('specialization')
    def specialize(self, bindings):
        mapping = {}
        for node in self.nodes:
            with diagnostic_scope(node, 'specialization'):
                attrs, source = dict(node.attrs), node.source
                ty = node.type.resolve(bindings)
                if node.op in {"input", "buffer_input", "reshape", "broadcast_to", "buffer_reshape", "buffer_broadcast_to"}:
                    attrs["shape"] = ty.shape
                if node.op == 'window': attrs['size'] = resolve_dimension(attrs['size'], bindings)
                if node.op == 'fold': attrs['extent'] = resolve_dimension(attrs['extent'],bindings)
                if node.op == 'shape_guard':
                    attrs['checks'] = tuple(TensorType(shape).resolve(bindings).shape for shape in attrs['checks'])
                if node.op in {'loop_result', 'conditional_result', 'while_result'}:
                    from .control_flow import regions, _canonical_region
                    specialized = [(name, region.specialize(bindings)) for name, region in regions(node)]
                    for name, region in specialized: attrs[name] = _canonical_region(region, node.attr(name))
                    source = source.with_regions(specialized)
                rebuilt = _rebuild(node.op, tuple(mapping[a] for a in node.args), attrs, ty.dtype)
                mapping[node] = replace(rebuilt, source=source)
        return Kernel(self.name, tuple(mapping[n] for n in self.outputs), locations=self.locations)

    @diagnose('input binding')
    def input_bindings(self, arrays):
        """Validate actual inputs without rebuilding the expression graph."""
        import numpy as np
        expected = {n.attr("name") for n in self.inputs}
        if set(arrays) != expected:
            raise ValueError(f"input names differ: expected {sorted(expected)}, got {sorted(arrays)}")
        bindings = {}
        for node in self.inputs:
            array = arrays[node.attr("name")]
            if not isinstance(array, np.ndarray): raise TypeError("inputs must be NumPy arrays")
            if array.dtype != np.dtype(node.dtype.numpy_name):
                raise TypeError(f"{node.attr('name')}: expected {node.dtype.numpy_name}, got {array.dtype}")
            if array.ndim != len(node.shape): raise ValueError("input rank mismatch")
            for dim, actual in zip(node.shape, array.shape):
                if isinstance(dim, str):
                    if dim in bindings and bindings[dim] != actual: raise ValueError(f"conflicting dimension {dim}")
                    bindings[dim] = actual
                elif not derived_dimension(dim) and dim != actual: raise ValueError("input shape mismatch")
        for node in self.inputs:
            for dim,actual in zip(node.shape,arrays[node.attr('name')].shape):
                if derived_dimension(dim) and resolve_dimension(dim,bindings) != actual:
                    raise ValueError('derived input shape mismatch')
        return bindings

    def bind(self, arrays):
        bindings = self.input_bindings(arrays)
        return self if self.is_concrete else self.specialize(bindings)

    def interpret(self, **arrays):
        from .interpreter import interpret
        from .source_memory import validate_bindings
        concrete = self.bind(arrays)
        validate_bindings(concrete, arrays)
        return interpret(concrete, arrays)
