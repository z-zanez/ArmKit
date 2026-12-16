"""Reduction coordinates independent of the vectorized output dimension."""
from dataclasses import dataclass


@dataclass(frozen=True)
class IndependentTraversal:
    shape: tuple
    reduction_axis: int
    vector_axis: int

    @property
    def prefix_axes(self):
        return tuple(i for i in range(len(self.shape))
                     if i not in (self.reduction_axis, self.vector_axis))

    @property
    def prefix_shape(self):
        return tuple(self.shape[i] for i in self.prefix_axes)

    @property
    def width(self):
        return self.shape[self.vector_axis]

    def coordinates(self, prefix, position, column):
        values = dict(zip(self.prefix_axes, prefix))
        values[self.reduction_axis] = position
        values[self.vector_axis] = column
        return tuple(values[i] for i in range(len(self.shape)))


def independent_traversal(shape, reduction_axis):
    """Keep output stores contiguous while traversing any reduction axis.

    A lane owns one output, so changing the vector axis never changes the
    order of additions for that output. Singleton kept dimensions do not
    change the output's linear offset.
    """
    axes = tuple(i for i in range(len(shape)) if i != reduction_axis)
    if not 0 <= reduction_axis < len(shape) or not axes:
        raise ValueError('independent traversal requires a non-reduced axis')
    return IndependentTraversal(tuple(shape), reduction_axis, axes[-1])
