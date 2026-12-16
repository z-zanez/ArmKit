from dataclasses import dataclass
from enum import Enum
import re


class DType(str, Enum):
    BOOL = "bool"
    I8 = "i8"
    U8 = "u8"
    I32 = "i32"
    F16 = "f16"
    BF16 = "bf16"
    F32 = "f32"
    F64 = "f64"

    @property
    def itemsize(self):
        """Storage width for compilation, without importing an array backend."""
        return {"bool": 1, "i8": 1, "u8": 1, "i32": 4, "f16": 2,
                "bf16": 2, "f32": 4, "f64": 8}[self.value]

    @property
    def numpy_name(self):
        if self == DType.BF16:
            from .bfloat16 import bfloat16_dtype
            return bfloat16_dtype()
        return {"bool": "bool", "i8": "int8", "u8": "uint8", "i32": "int32",
                "f16": "float16", "f32": "float32", "f64": "float64"}[self.value]

    @property
    def accumulator(self):
        return {DType.I8: DType.I32, DType.U8: DType.I32,
                DType.F16: DType.F32, DType.BF16: DType.F32}.get(self, self)

    @property
    def floating(self):
        return self in {DType.F16, DType.BF16, DType.F32, DType.F64}


def valid_name(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", value) is not None


@dataclass(frozen=True)
class SliceDim:
    extent: object
    start: int | None
    stop: int | None
    step: int

    def __post_init__(self):
        if not valid_dimension(self.extent): raise ValueError("invalid sliced dimension")
        if any(value is not None and type(value) is not int for value in (self.start, self.stop)):
            raise ValueError("slice bounds must be integers or None")
        if type(self.step) is not int or self.step == 0:
            raise ValueError("slice step must be a nonzero integer")

    def resolve(self, bindings):
        size = resolve_dimension(self.extent, bindings)
        return len(range(*slice(self.start, self.stop, self.step).indices(size)))


@dataclass(frozen=True)
class BroadcastDim:
    left: object
    right: object

    def __post_init__(self):
        if not valid_dimension(self.left) or not valid_dimension(self.right):
            raise ValueError("invalid broadcast dimension")
        if not (derived_dimension(self.left) or derived_dimension(self.right)):
            raise ValueError("deferred broadcast requires a derived dimension")

    def resolve(self, bindings):
        left = resolve_dimension(self.left, bindings)
        right = resolve_dimension(self.right, bindings)
        return broadcast_shape((left,), (right,))[0]


@dataclass(frozen=True)
class ProductDim:
    factors: tuple

    def __post_init__(self):
        if type(self.factors) is not tuple or not self.factors or any(not valid_dimension(d) for d in self.factors):
            raise ValueError('invalid dimension product')

    def resolve(self, bindings):
        import math
        return math.prod(resolve_dimension(d, bindings) for d in self.factors)


@dataclass(frozen=True)
class MatchDim:
    left: object
    right: object

    def __post_init__(self):
        if not valid_dimension(self.left) or not valid_dimension(self.right):
            raise ValueError('invalid matched dimension')

    def resolve(self, bindings):
        left, right = resolve_dimension(self.left, bindings), resolve_dimension(self.right, bindings)
        if left != right: raise ValueError('contracted dimensions must match pairwise')
        return left


def dimension_product(dimensions):
    factors, constant = [], 1
    for dimension in dimensions:
        if not valid_dimension(dimension): raise ValueError('invalid dimension product factor')
        values = dimension.factors if isinstance(dimension, ProductDim) else (dimension,)
        for value in values:
            if type(value) is int: constant *= value
            else: factors.append(value)
    # Keep deferred checks even when another factor is zero.
    if not factors: return constant
    if constant != 1: factors.insert(0, constant)
    return factors[0] if len(factors) == 1 else ProductDim(tuple(factors))


@dataclass(frozen=True)
class MinimumDim:
    left: object
    right: object

    def __post_init__(self):
        if not valid_dimension(self.left) or not valid_dimension(self.right):
            raise ValueError('invalid minimum dimension')

    def resolve(self, bindings):
        return min(resolve_dimension(self.left,bindings),resolve_dimension(self.right,bindings))


def dimension_minimum(left, right):
    expression = MinimumDim(left,right)
    if type(left) is int and type(right) is int: return expression.resolve({})
    return left if left == right else expression


@dataclass(frozen=True)
class QuotientDim:
    extent: object
    divisor: int

    def __post_init__(self):
        if not valid_dimension(self.extent) or type(self.divisor) is not int or self.divisor < 1:
            raise ValueError('invalid dimension quotient')

    def resolve(self, bindings):
        extent = resolve_dimension(self.extent, bindings)
        if extent % self.divisor:
            raise ValueError('group count must divide the channel dimension')
        return extent // self.divisor


def dimension_quotient(extent, divisor):
    expression = QuotientDim(extent, divisor)
    return expression.resolve({}) if type(extent) is int else expression


@dataclass(frozen=True)
class WindowDim:
    extent: object
    size: object
    stride: int
    dilation: int
    before: int
    after: int

    def __post_init__(self):
        if not valid_dimension(self.extent) or not valid_dimension(self.size):
            raise ValueError('invalid window dimension')
        if type(self.size) is int and self.size == 0:
            raise ValueError('window size must be positive')
        if any(type(v) is not int or v < 1 for v in (self.stride, self.dilation)):
            raise ValueError('window stride and dilation must be positive integers')
        if any(type(v) is not int or v < 0 for v in (self.before, self.after)):
            raise ValueError('window padding must be nonnegative integers')

    def resolve(self, bindings):
        extent, size = resolve_dimension(self.extent, bindings), resolve_dimension(self.size, bindings)
        if size == 0: raise ValueError('window size must be positive')
        effective = self.dilation * (size - 1) + 1
        return max(0, (extent + self.before + self.after - effective) // self.stride + 1)


@dataclass(frozen=True)
class TransposedWindowDim:
    extent: object
    size: object
    stride: int
    dilation: int
    before: int
    after: int
    output_padding: int

    def __post_init__(self):
        WindowDim(self.extent,self.size,self.stride,self.dilation,self.before,self.after)
        if type(self.output_padding) is not int or not 0 <= self.output_padding < max(self.stride,self.dilation):
            raise ValueError('output padding must be nonnegative and smaller than stride or dilation')
        if type(self.extent) is int and self.extent == 0:
            raise ValueError('transposed convolution spatial inputs must be positive')

    def resolve(self, bindings):
        extent, size = resolve_dimension(self.extent,bindings), resolve_dimension(self.size,bindings)
        if extent == 0 or size == 0:
            raise ValueError('transposed convolution spatial inputs and kernels must be positive')
        result = (extent-1)*self.stride + self.dilation*(size-1)+1-self.before-self.after+self.output_padding
        if result < 0: raise ValueError('transposed convolution output extent must be nonnegative')
        return result


@dataclass(frozen=True)
class FoldDim:
    extent: object
    positions: object
    size: object
    stride: int
    dilation: int
    before: int
    after: int

    def __post_init__(self):
        if not valid_dimension(self.positions): raise ValueError('invalid fold positions')
        WindowDim(self.extent,self.size,self.stride,self.dilation,self.before,self.after)

    def resolve(self, bindings):
        expected = WindowDim(self.extent,self.size,self.stride,self.dilation,self.before,self.after).resolve(bindings)
        if resolve_dimension(self.positions,bindings) != expected:
            raise ValueError('fold positions must match window geometry')
        return resolve_dimension(self.extent,bindings)


def derived_dimension(dim):
    return isinstance(dim, (SliceDim, BroadcastDim, ProductDim, MatchDim, MinimumDim, QuotientDim, WindowDim, TransposedWindowDim, FoldDim))


def valid_dimension(dim):
    return (type(dim) is int and dim >= 0) or valid_name(dim) or derived_dimension(dim)


def resolve_dimension(dim, bindings):
    value = dim.resolve(bindings) if derived_dimension(dim) else bindings[dim] if isinstance(dim, str) else dim
    if type(value) is not int or value < 0:
        raise ValueError("dimension bindings must be nonnegative integers")
    return value


def decode_dimension(dim):
    if isinstance(dim, dict):
        if set(dim) == {'transposed_window'} and type(dim['transposed_window']) is list and len(dim['transposed_window']) == 7:
            extent,size,stride,dilation,before,after,output_padding = dim['transposed_window']
            return TransposedWindowDim(decode_dimension(extent),decode_dimension(size),stride,dilation,before,after,output_padding)
        if set(dim) == {'minimum'} and type(dim['minimum']) is list and len(dim['minimum']) == 2:
            return MinimumDim(*(decode_dimension(d) for d in dim['minimum']))
        if set(dim) == {'fold'} and type(dim['fold']) is list and len(dim['fold']) == 7:
            extent, positions, size, stride, dilation, before, after = dim['fold']
            return FoldDim(decode_dimension(extent),decode_dimension(positions),decode_dimension(size),stride,dilation,before,after)
        if set(dim) == {'quotient'} and type(dim['quotient']) is list and len(dim['quotient']) == 2:
            return QuotientDim(decode_dimension(dim['quotient'][0]), dim['quotient'][1])
        if set(dim) == {'window'} and type(dim['window']) is list and len(dim['window']) == 6:
            extent, size, stride, dilation, before, after = dim['window']
            return WindowDim(decode_dimension(extent), decode_dimension(size), stride, dilation, before, after)
        if set(dim) == {'product'} and type(dim['product']) is list:
            return ProductDim(tuple(decode_dimension(d) for d in dim['product']))
        if set(dim) == {'match'} and type(dim['match']) is list and len(dim['match']) == 2:
            return MatchDim(*(decode_dimension(d) for d in dim['match']))
        if set(dim) == {"broadcast"} and isinstance(dim["broadcast"], list) and len(dim["broadcast"]) == 2:
            return BroadcastDim(*(decode_dimension(d) for d in dim["broadcast"]))
        if set(dim) != {"slice_length"} or not isinstance(dim["slice_length"], list) or len(dim["slice_length"]) != 4:
            raise ValueError("invalid serialized dimension expression")
        extent, start, stop, step = dim["slice_length"]
        return SliceDim(decode_dimension(extent), start, stop, step)
    return dim


def serialize_value(value):
    if isinstance(value, TransposedWindowDim):
        return {'transposed_window': [serialize_value(value.extent),serialize_value(value.size),
                                     value.stride,value.dilation,value.before,value.after,value.output_padding]}
    if isinstance(value, MinimumDim): return {'minimum': [serialize_value(value.left),serialize_value(value.right)]}
    if isinstance(value, FoldDim):
        return {'fold': [serialize_value(value.extent),serialize_value(value.positions),serialize_value(value.size),
                         value.stride,value.dilation,value.before,value.after]}
    if isinstance(value, QuotientDim): return {'quotient': [serialize_value(value.extent), value.divisor]}
    if isinstance(value, WindowDim):
        return {'window': [serialize_value(value.extent), serialize_value(value.size),
                           value.stride, value.dilation, value.before, value.after]}
    if isinstance(value, ProductDim): return {'product': [serialize_value(d) for d in value.factors]}
    if isinstance(value, MatchDim): return {'match': [serialize_value(value.left), serialize_value(value.right)]}
    if isinstance(value, BroadcastDim):
        return {"broadcast": [serialize_value(value.left), serialize_value(value.right)]}
    if isinstance(value, SliceDim):
        return {"slice_length": [serialize_value(value.extent), value.start, value.stop, value.step]}
    if isinstance(value, (tuple, list)): return [serialize_value(x) for x in value]
    if isinstance(value, dict): return {key: serialize_value(x) for key, x in value.items()}
    return value


@dataclass(frozen=True)
class TensorType:
    shape: tuple
    dtype: DType = DType.F32

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(decode_dimension(d) for d in self.shape))
        object.__setattr__(self, "dtype", DType(self.dtype))
        for dim in self.shape:
            if not valid_dimension(dim):
                raise ValueError(f"invalid dimension {dim!r}: expected nonnegative integer or symbol")

    def resolve(self, bindings):
        shape = tuple(resolve_dimension(d, bindings) for d in self.shape)
        return TensorType(shape, self.dtype)

    def to_dict(self):
        return {"shape": serialize_value(self.shape), "dtype": self.dtype.value}


def broadcast_shape(a, b):
    rank = max(len(a), len(b))
    a = (1,) * (rank - len(a)) + tuple(a)
    b = (1,) * (rank - len(b)) + tuple(b)
    result = []
    for x, y in zip(a, b):
        if x == y or y == 1:
            result.append(x)
        elif x == 1:
            result.append(y)
        elif derived_dimension(x) or derived_dimension(y):
            result.append(BroadcastDim(x, y))
        else:
            raise ValueError(f"incompatible broadcast dimensions: {x!r} and {y!r}")
    return tuple(result)
