"""Preserve affine outer coordinates instead of decoding flattened rows."""
from .lowering import Instruction
from .sve_reduction import _OUTPUT_STORES
from .vector_domain import axis


def output(lowerer, node, output_id, *, outputs=None):
    outputs = ((output_id, node),) if outputs is None else outputs
    vector_axis = axis(node.shape)
    # Integer-only gathers retain the compact traversal: nested addressing
    # regresses low-arithmetic reverse streams on both supported backends.
    if (not any(expression.dtype.floating for _, expression in outputs)
            or lowerer.schedule.tile[0] != 1 or not all(d > 0 for d in node.shape)
            or sum(d > 1 for d in node.shape[:vector_axis]) < 2):
        return None
    n, width = node.shape[vector_axis], lowerer.schedule.tile[1]
    if vector_axis == len(node.shape)-1 and (
            lowerer.output_strategy(node) is not None
            or (len(outputs) > 1 and n >= 4*lowerer.lanes)):
        return None

    def columns(prefix):
        group = lowerer.value('i64')
        body = []
        start = lowerer.binary(body, 'mul', group, lowerer.const(body, width))
        for offset in range(0, width, lowerer.lanes):
            column = lowerer.binary(body, 'add', start, lowerer.const(body, offset))
            valid = lowerer.binary(body, 'lt', column, lowerer.const(body, n), 'bool')
            nested = []
            pg = lowerer.emit(nested, 'arm_predicate', 'vpred',
                             lowerer.binary(nested, 'sub', lowerer.const(nested, n), column))
            indices = (*prefix, column, *(lowerer.const(nested, 0) for _ in node.shape[vector_axis+1:]))
            cache = {}
            for destination, expression in outputs:
                value = lowerer.vector_expression(expression, indices, vector_axis, pg, nested, cache)
                address = lowerer.output_offset(expression.shape, indices, nested)
                attrs = {'output': destination}
                if vector_axis != len(expression.shape)-1:
                    attrs['vector_axis'] = vector_axis
                nested.append(Instruction(_OUTPUT_STORES[expression.dtype.value],
                                          args=(pg, address, value), attrs=attrs))
            body.append(Instruction('if', args=(valid,), body=nested))
        return [Instruction('for', attrs={'iv': group, 'extent': (n+width-1)//width}, body=body)]

    def rows(dimension, prefix):
        if dimension == vector_axis:
            return columns(prefix)
        extent = node.shape[dimension]
        if extent == 1:
            body = []
            coordinate = lowerer.const(body, 0)
            body.extend(rows(dimension+1, (*prefix, coordinate)))
            return body
        coordinate = lowerer.value('i64')
        return [Instruction('for', attrs={'iv': coordinate, 'extent': extent},
                            body=rows(dimension+1, (*prefix, coordinate)))]

    return rows(0, ())
