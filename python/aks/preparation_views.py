"""Metadata-only identities for physical input views used by packed operands."""
from dataclasses import replace

import numpy as np

from .indexing import decode_index
from .tensor_metadata import _TensorView


def operand_view(node, program, inputs, *, storage=None):
    """Return domain, origin, dtype, shape and signed byte strides, without reads.

    Bundle inspectors supply logical storage origins instead of the placeholder
    addresses of virtual arrays. Never infer equivalence from tensor contents.
    """
    def visit(value):
        if value.op == 'input':
            array = inputs[program.kernel.inputs.index(value)]
            if type(array) is _TensorView:
                return ('virtual', array.storage), array
            domain, origin = (('address', array.ctypes.data) if storage is None
                              else storage(array, value))
            return domain, _TensorView('operand', array.shape, array.strides,
                                      array.itemsize, int(origin))
        domain, source = visit(value.args[0])
        if value.op == 'transpose':
            axes = value.attr('axes')
            return domain, replace(source, shape=tuple(source.shape[i] for i in axes),
                                   strides=tuple(source.strides[i] for i in axes))
        if value.op == 'index':
            return domain, source[decode_index(value.attr('index'))]
        raise ValueError('packed operand must be an input view')

    domain, view = visit(node)
    return domain, view.offset, np.dtype(node.dtype.numpy_name).str, view.shape, view.strides
