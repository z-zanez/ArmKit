"""Zero-copy logical views of reference storage, not tensor-value snapshots."""

import math

from .indexing import decode_index


VIEW_OPS = frozenset(('buffer_index', 'buffer_transpose', 'buffer_reshape', 'buffer_broadcast_to'))


def reference_root(node):
    while node.op in VIEW_OPS: node = node.args[0]
    return node


def reference_path(reference, sources):
    """Resolve captured references and retain logical-to-root mapping order."""
    source, chain = reference, []
    while source.op in VIEW_OPS or source in sources:
        if source.op in VIEW_OPS:
            chain.append(source)
            source = source.args[0]
        else:
            source = sources[source]
    return source, tuple(chain)


def rebuild_view(op, args, attrs):
    from .source_memory import is_reference
    if len(args) != 1 or not is_reference(args[0]):
        raise TypeError('reference views require one reference operand')
    source = args[0]
    field = {'buffer_index': 'index', 'buffer_transpose': 'axes',
             'buffer_reshape': 'shape', 'buffer_broadcast_to': 'shape'}[op]
    if set(attrs) != {field}: raise ValueError('invalid reference view attributes')
    if op == 'buffer_index': return source[decode_index(attrs['index'])]
    if op == 'buffer_transpose': return source.transpose(*attrs['axes'])
    if op == 'buffer_reshape': return source.reshape(attrs['shape'])
    return source.broadcast_to(attrs['shape'])


class InterpretedReferenceView:
    """Lazy NumPy oracle; even noncontiguous reshape never copies user data."""

    def __init__(self, source, node):
        self.source, self.node = source, node
        self.shape, self.dtype = node.shape, source.dtype
        self.size = math.prod(self.shape)

    @property
    def flat(self): return self

    def offset(self, index):
        import numpy as np
        if not 0 <= index < self.size: raise IndexError('reference view index out of bounds')
        if self.node.op == 'buffer_reshape': return index
        coordinates = np.unravel_index(index, self.shape)
        if self.node.op == 'buffer_transpose':
            mapped = [0] * len(coordinates)
            for axis, source_axis in enumerate(self.node.attr('axes')):
                mapped[source_axis] = coordinates[axis]
        elif self.node.op == 'buffer_broadcast_to':
            shift = len(self.shape) - len(self.source.shape)
            mapped = [0 if extent == 1 else coordinates[axis + shift]
                      for axis, extent in enumerate(self.source.shape)]
        else:
            mapped, source_axis, output_axis = [], 0, 0
            for descriptor in self.node.attr('index'):
                if descriptor[0] == 'newaxis':
                    output_axis += 1
                    continue
                extent = self.source.shape[source_axis]
                source_axis += 1
                if descriptor[0] == 'integer':
                    mapped.append(descriptor[1] % extent)
                else:
                    start, _, step = slice(*descriptor[1:]).indices(extent)
                    mapped.append(start + coordinates[output_axis] * step)
                    output_axis += 1
        return int(np.ravel_multi_index(tuple(mapped), self.source.shape)) if mapped else 0

    def __getitem__(self, index): return self.source.flat[self.offset(index)]

    def __setitem__(self, index, value): self.source.flat[self.offset(index)] = value


def bind_reference(lowerer, parameter, source):
    lowerer.reference_sources[parameter] = source
    root, _ = reference_path(source, lowerer.reference_sources)
    lowerer.buffer_refs[parameter] = lowerer.buffer_refs[root]


def lower_address(lowerer, reference, index, body):
    """Check the view domain, then map its C-order index into root storage."""
    from .atomic_memory import ATOMIC_BOUNDS_STATUS
    from .lowering import Instruction
    source, chain = reference_path(reference, lowerer.reference_sources)
    buffer = lowerer.buffer_refs[source]
    if not chain: return buffer, index
    count = math.prod(reference.shape)
    if count > 2**63 - 1: raise ValueError('reference view exceeds signed index range')
    nonnegative = lowerer.emit(body, 'ge', 'bool', index, lowerer.const(body, 0))
    within = lowerer.emit(body, 'lt', 'bool', index, lowerer.const(body, count))
    valid = lowerer.emit(body, 'logical_and', 'bool', nonnegative, within)
    body.append(Instruction('check', args=(valid,), attrs={'status': ATOMIC_BOUNDS_STATUS}))
    # Empty views always fail the active-lane check; do not emit division by zero.
    if not count: return buffer, index
    for view in chain:
        if view.op == 'buffer_reshape': continue
        coordinates = lowerer.unravel(view.shape, index, body)
        if view.op == 'buffer_index':
            mapped = lowerer.index_coordinates(view, coordinates, body)
        elif view.op == 'buffer_transpose':
            mapped = [None] * len(coordinates)
            for axis, source_axis in enumerate(view.attr('axes')):
                mapped[source_axis] = coordinates[axis]
        else:
            mapped = lowerer.broadcast_indices(body, coordinates, view.args[0].shape)
        index = lowerer.const(body, 0)
        for coordinate, extent in zip(mapped, view.args[0].shape):
            index = lowerer.emit(body, 'add', 'i64',
                lowerer.emit(body, 'mul', 'i64', index, lowerer.const(body, extent)), coordinate)
    return buffer, index
