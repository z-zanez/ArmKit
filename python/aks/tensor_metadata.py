"""Allocation-free strided views for compiler-owned storage descriptions."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class _TensorView:
    storage: str
    shape: tuple
    strides: tuple
    itemsize: int
    offset: int = 0

    def __post_init__(self):
        if type(self.storage) is not str or not self.storage:
            raise ValueError('metadata view needs a storage identity')
        if (type(self.shape) is not tuple or type(self.strides) is not tuple or
                len(self.shape) != len(self.strides) or
                any(type(n) is not int or n < 0 for n in self.shape) or
                any(type(s) is not int for s in self.strides)):
            raise ValueError('metadata shape and byte strides must have matching ranks')
        if type(self.itemsize) is not int or self.itemsize <= 0 or type(self.offset) is not int:
            raise ValueError('metadata requires positive itemsize and integer offset')

    @property
    def ndim(self): return len(self.shape)

    @property
    def size(self): return math.prod(self.shape)

    @classmethod
    def contiguous(cls, storage, shape, itemsize, offset=0):
        shape = tuple(shape)
        stride, strides = itemsize, []
        for n in reversed(shape):
            strides.append(stride)
            stride *= max(1, n)
        return cls(storage, shape, tuple(reversed(strides)), itemsize, offset)

    def __getitem__(self, indices):
        indices = indices if type(indices) is tuple else (indices,)
        if sum(i is not None for i in indices) > self.ndim:
            raise IndexError('too many metadata view indices')
        indices += (slice(None),)*(self.ndim-sum(i is not None for i in indices))
        axis, offset, shape, strides = 0, self.offset, [], []
        for index in indices:
            if index is None:
                shape.append(1)
                strides.append(0)
                continue
            extent, stride = self.shape[axis], self.strides[axis]
            axis += 1
            if type(index) is int:
                position = index+extent if index < 0 else index
                if not 0 <= position < extent: raise IndexError('metadata view index out of bounds')
                offset += position*stride
            elif type(index) is slice:
                start, stop, step = index.indices(extent)
                length = len(range(start, stop, step))
                # NumPy leaves the pointer at the source origin for empty slices.
                if length: offset += start*stride
                shape.append(length)
                strides.append(stride*step)
            else:
                raise TypeError('metadata views support only integer, slice and newaxis indices')
        return _TensorView(self.storage, tuple(shape), tuple(strides), self.itemsize, offset)

    def broadcast_to(self, shape):
        shape = tuple(shape)
        if len(shape) < self.ndim: raise ValueError('metadata broadcast loses dimensions')
        source = (1,)*(len(shape)-self.ndim)+self.shape
        strides = (0,)*(len(shape)-self.ndim)+self.strides
        if any(n != m and n != 1 for n, m in zip(source, shape)):
            raise ValueError('metadata view cannot broadcast to requested shape')
        return _TensorView(self.storage, shape, tuple(0 if n == 1 else s for n, s in zip(source, strides)),
                           self.itemsize, self.offset)

    def bounds(self, deltas=(), active=None):
        if not self.size: return self.offset, self.offset
        active = {} if active is None else active
        extents = tuple((n-1)*s for n, s in zip(self.shape, self.strides))
        low = self.offset + sum(min(0, s) for s in extents)
        high = self.offset + sum(max(0, s) for s in extents) + self.itemsize
        for axis, delta in enumerate(deltas):
            if not delta: continue
            left, right = active[axis]
            low += min(delta*left, delta*right)
            high += max(delta*left, delta*right)
        return low, high
