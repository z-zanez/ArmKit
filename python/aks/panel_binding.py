"""Relocate affine tensor views in private, synchronous NUMPy launches."""

import numpy as np

from .composition import PreparedComposition
from .parallel import PreparedLaunch
from .pool import PreparedBatch, PreparedGraph
from .runtime import PreparedCall
from .static_scratch import StaticScratchBatch


def _leaves(call):
    if type(call) is PreparedCall:
        return [call]
    if type(call) is PreparedLaunch and type(call._batch) in (PreparedBatch, StaticScratchBatch):
        return list(call._batch._calls)
    if type(call) is PreparedComposition and type(call.graph) is PreparedGraph:
        leaves = []
        for child in call.graph.original_calls:
            group = _leaves(child)
            if group is None:
                return None
            leaves.extend(group)
        return leaves
    return None


def _pointer(a):
    return a.__array_interface__['data'][0]


class PanelBinding:
    def __init__(self, slots, starts):
        self.slots = slots
        self.starts = starts
        self.active = False

    @classmethod
    def from_call(cls, prepared, inputs, output):
        leaves = _leaves(prepared.native_call)
        if not leaves:
            return None
        roots = (*inputs, output)
        if any(not a.size or not (a.flags.c_contiguous or a.flags.f_contiguous) for a in roots):
            return None
        starts = [_pointer(a) for a in roots]
        slots = [[] for a in roots]
        for leaf in leaves:
            for table, views in ((leaf._inputs, leaf.inputs), (leaf._outputs, leaf.outputs)):
                for index, view in enumerate(views):
                    if not view.size:
                        return None
                    address = table[index]
                    for root, start, group in zip(roots, starts, slots):
                        if start <= address < start + root.nbytes and np.shares_memory(view, root):
                            low = high = address
                            for extent, stride in zip(view.shape, view.strides):
                                span = (extent - 1) * stride
                                low += min(0, span)
                                high += max(0, span)
                            if low < start or high + view.itemsize > start + root.nbytes:
                                return None
                            group.append((table, index, address - start))
                            break
        if not all(slots):
            return None
        return cls(slots, starts)

    def _bind(self, addresses):
        for address, group in zip(addresses, self.slots):
            for table, index, offset in group:
                table[index] = address + offset

    def replay(self, arrays, output, call):
        """Private descriptor tables are only dereferenced during a locked call."""
        if self.active:
            raise RuntimeError('direct call is already in use')
        self.active = True
        try:
            for i, array in enumerate((*arrays, output)):
                address = _pointer(array)
                if self.starts[i] != address:
                    for table, index, offset in self.slots[i]:
                        table[index] = address + offset
                    self.starts[i] = address
            call()
        finally:
            self.active = False
        return output

    def run(self, arrays, output, call):
        # All patches target operand tables owned exclusively by this cached call.
        # Original workspace and stride descriptors stay valid. The owner lock
        # spans both patching and synchronous execution.
        if self.active:
            raise RuntimeError('direct panel call is already in use')
        self.active = True
        try:
            self._bind(tuple(_pointer(a) for a in (*arrays, output)))
            call()
        finally:
            self._bind(self.starts)
            self.active = False
        return output
