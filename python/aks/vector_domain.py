"""Contiguous vector coordinates without treating unit suffixes as rows."""
import math


def axis(shape):
    if not math.prod(shape):
        return len(shape) - 1
    return next((i for i in range(len(shape) - 1, -1, -1) if shape[i] != 1), len(shape) - 1)


def coordinates(lowerer, shape, vector_axis, row, column, body):
    if not shape:
        return ()
    return (lowerer.unravel(shape[:vector_axis], row, body) + (column,) +
            tuple(lowerer.const(body, 0) for _ in shape[vector_axis + 1:]))


def evaluate(lowerer, sources, indices, vector_axis, predicate, body, cache):
    return tuple(lowerer.vector_expression(source, indices, vector_axis, predicate, body, cache)
                 for source in sources)
