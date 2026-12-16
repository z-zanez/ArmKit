"""Opt-in host allocations for detecting persistent writes outside array views."""

import math
import operator

import numpy as np


class BufferCorruptionError(AssertionError):
    """Changed bytes, with offsets relative to the first logical element."""

    def __init__(self, region, byte_count, offsets):
        self.region, self.byte_count, self.offsets = region, byte_count, tuple(offsets)
        super().__init__(f'{region}: {byte_count} changed bytes; first byte offsets {self.offsets}')


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(name + ' must be an integer, not bool')
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(name + ' must be an integer') from None


class GuardedArray:
    """Own an aligned array, external guards, stride-hole mask and byte snapshot.

    Use guarded_empty or guarded_copy. check() must run after all users finish;
    these allocations are neither page protection nor a race/read sanitizer.
    """

    @property
    def array(self):
        return self._array

    def _metadata(self):
        array = self._array
        return (array.ctypes.data, array.shape, array.strides, array.dtype, array.flags.writeable)

    def _checkpoint(self):
        if hasattr(self, '_baseline'):
            np.copyto(self._baseline, self._storage)
        else:
            self._baseline = self._storage.copy()
        self._original_metadata = self._metadata()

    def check(self, *, unchanged=False):
        """Check guards/holes, and optionally every byte against the initial copy."""
        if type(unchanged) is not bool:
            raise TypeError('unchanged must be bool')
        if self._metadata() != self._original_metadata:
            raise RuntimeError('guarded array metadata changed; restore it before checking bytes')
        outside, inside, outside_offsets, inside_offsets = 0, 0, [], []
        # Bound temporary comparison memory independently of the allocation span.
        for start in range(0, self._storage.size, 262144):
            end = min(self._storage.size, start + 262144)
            changed = self._storage[start:end] != self._baseline[start:end]
            touched = self._touched[start:end]
            bad = np.flatnonzero(changed & ~touched)
            outside += bad.size
            outside_offsets.extend(int(index) + start - self._offset for index in bad[:8-len(outside_offsets)])
            if unchanged:
                bad = np.flatnonzero(changed & touched)
                inside += bad.size
                inside_offsets.extend(int(index) + start - self._offset for index in bad[:8-len(inside_offsets)])
        if outside:
            raise BufferCorruptionError('outside-view', int(outside), outside_offsets)
        if inside:
            raise BufferCorruptionError('array-values', int(inside), inside_offsets)


def guarded_empty(shape, dtype='float32', *, strides=None, guard_bytes=256,
                  alignment=64, max_bytes=64 * 1024 * 1024):
    """Allocate diagnostic storage, preserving explicit byte strides.

    max_bytes bounds the three owned byte arrays together (storage, mask and
    snapshot). Values are unspecified. Runtime legality is checked separately.
    """
    if isinstance(shape, (int, np.integer)):
        shape = (shape,)
    shape = tuple(_integer(value, 'shape extent') for value in shape)
    if any(value < 0 or value > np.iinfo(np.intp).max for value in shape):
        raise ValueError('shape extents must fit nonnegative platform indices')
    dtype = np.dtype(dtype)
    if dtype.hasobject or dtype.fields is not None or dtype.subdtype is not None or not dtype.itemsize:
        raise TypeError('guarded storage requires a fixed-size scalar dtype without objects')
    if strides is None:
        step, inferred = dtype.itemsize, []
        for extent in reversed(shape):
            inferred.append(step)
            step *= max(extent, 1)
        strides = tuple(reversed(inferred))
    else:
        strides = tuple(_integer(value, 'byte stride') for value in strides)
    if len(strides) != len(shape) or any(value % dtype.itemsize or abs(value) > np.iinfo(np.intp).max for value in strides):
        raise ValueError('strides must match rank and contain whole elements fitting platform indices')
    guard_bytes, alignment, max_bytes = (_integer(value, name) for value, name in
                                       ((guard_bytes, 'guard_bytes'), (alignment, 'alignment'), (max_bytes, 'max_bytes')))
    if guard_bytes < 1 or alignment < dtype.alignment or alignment & (alignment - 1) or max_bytes < 1:
        raise ValueError('positive guards/budget and a dtype-aligned power-of-two alignment are required')
    count = math.prod(shape)
    low = sum(min(0, (extent-1)*stride) for extent, stride in zip(shape, strides)) if count else 0
    high = sum(max(0, (extent-1)*stride) for extent, stride in zip(shape, strides)) if count else 0
    span = high - low + dtype.itemsize if count else 0
    size = 2 * guard_bytes + alignment - 1 + span
    if size > np.iinfo(np.intp).max or 3 * size > max_bytes:
        raise ValueError('guarded allocation exceeds max_bytes (storage, mask and snapshot)')
    result = GuardedArray()
    result._storage = np.full(size, 165, dtype='u1')
    result._offset = guard_bytes - low
    result._offset += -(result._storage.ctypes.data + result._offset) % alignment
    result._array = np.ndarray(shape, dtype, result._storage, result._offset, strides)
    result._touched = np.zeros(size, dtype=bool)
    # Mark the union of element bytes, including broadcast/overlapping views.
    mask = np.ndarray(shape, dtype=f'V{dtype.itemsize}', buffer=result._touched,
                      offset=result._offset, strides=strides)
    mask[...] = np.void(b'\x01' * dtype.itemsize)
    result._checkpoint()
    return result


def guarded_copy(array, **options):
    """Copy a NumPy view with the same shape, dtype, strides and writeability.

    Different calls do not preserve inter-array aliasing or NUMA placement.
    Use the same guarded view explicitly when testing intentional in-place work.
    """
    if type(array) is not np.ndarray:
        raise TypeError('guarded_copy requires a plain numpy.ndarray')
    if 'strides' in options:
        raise TypeError('guarded_copy preserves the source strides')
    result = guarded_empty(array.shape, array.dtype, strides=array.strides, **options)
    np.copyto(result.array, array, casting='no')
    result.array.flags.writeable = array.flags.writeable
    result._checkpoint()
    return result
