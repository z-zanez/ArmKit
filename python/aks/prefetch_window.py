"""Byte-based lookahead bounds for a proved contiguous physical stream.

The caller supplies the selected layout's element width and iteration stride.
This layer neither guesses a processor frequency nor chooses a cache level.
It bounds hint addresses, not hardware cache-line fills or measured traffic.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class PrefetchWindow:
    iterations: int
    step_elements: int
    element_bytes: int
    ahead_iterations: int

    @property
    def prefix_iterations(self):
        return self.iterations - self.ahead_iterations

    @property
    def ahead_elements(self):
        return self.ahead_iterations * self.step_elements

    @property
    def ahead_bytes(self):
        return self.ahead_elements * self.element_bytes

    @property
    def valid_bytes(self):
        return self.iterations * self.step_elements * self.element_bytes

    @property
    def last_hint_byte(self):
        return (self.iterations - 1) * self.step_elements * self.element_bytes


def bounded_lookahead(iterations, step_elements, element_bytes, distance_bytes,
                      *, minimum_windows=16):
    """Split full physical iterations into hinted prefix and unchanged suffix.

    Logical transposes, gathers, view origins and producer dependencies must
    be resolved by the caller before using this contiguous relative interval.
    No hint is added for a short stream or an unrepresentable byte span.
    """
    if type(iterations) is not int or iterations < 0:
        raise ValueError('prefetch iterations must be a nonnegative integer')
    if any(type(v) is not int or v <= 0 for v in
           (step_elements, element_bytes, distance_bytes, minimum_windows)):
        raise ValueError('prefetch widths, byte distance and amortization must be positive integers')
    stride_bytes = step_elements * element_bytes
    ahead = (distance_bytes + stride_bytes - 1) // stride_bytes
    if (iterations < minimum_windows * ahead
            or iterations * stride_bytes > (1 << 63) - 1):
        return None
    return PrefetchWindow(iterations, step_elements, element_bytes, ahead)


def bounded_address_lookahead(stream, allocation_start, allocation_bytes,
                              access_bytes, distance_bytes, *, minimum_windows=16):
    """Connect a proved address stream to one live allocation's byte bounds.

    The caller must separately establish producer completion and allocation
    lifetime. Allocation bounds alone never establish that data is ready.
    Reverse or stationary streams currently retain the preceding policy.
    """
    from .address_stream import AddressStream
    if not isinstance(stream, AddressStream):
        raise TypeError('an address-stream proof is required')
    if (type(allocation_start) is not int or allocation_start < 0 or
            any(type(v) is not int or v <= 0 for v in (allocation_bytes,access_bytes))):
        raise ValueError('valid allocation and access byte widths required')
    stop = allocation_start + allocation_bytes
    if (stop > (1 << 63)-1 or stream.step_bytes <= 0 or
            stream.low_byte < allocation_start or stream.high_byte < stream.low_byte or
            stream.high_byte + access_bytes > stop):
        return None
    return bounded_lookahead(stream.iterations,stream.step_bytes,1,distance_bytes,
                             minimum_windows=minimum_windows)
