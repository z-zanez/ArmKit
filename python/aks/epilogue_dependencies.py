"""Identify independent expressions that do not end an export frontier.

This proof permits searching past a private read; it does not move that read,
mark it completed, or permit a fused consumer to use an unavailable value.
"""
from .sve_reduction_group import _PURE


def private_indexed_operand(driver, node, pending):
    """Recognize the private-slice products benefiting from export fusion."""
    while node.op in {'after', 'reshape', 'transpose', 'cast'}:
        node = node.args[1] if node.op == 'after' else node.args[0]
    return node.op == 'gather' and independent_expression(driver, node, pending)


def independent_expression(driver, node, pending):
    def completed(token):
        if token in driver.region_values or token.op in {'constant', 'memory_anchor'}:
            return True
        if (token in driver.materialized and token not in pending
                and token not in driver.filling_materialized):
            return True
        if token.op == 'memory_token':
            return completed(token.args[0])
        return token.op == 'after' and all(completed(a) for a in token.args)

    stable = {}
    def visit(value):
        if value in stable:
            return stable[value]
        if (value in driver.materialized and value not in pending
                and value not in driver.filling_materialized):
            result = True
        elif value in driver.region_values or value.op in {'constant', 'arange', 'input', 'constant_table'}:
            result = True
        elif value.op == 'after':
            result = completed(value.args[0]) and visit(value.args[1])
        elif value.op == 'gather':
            source = value.args[0]
            while source not in driver.materialized:
                if source.op == 'reshape':
                    source = source.args[0]
                elif source.op == 'after' and completed(source.args[0]):
                    source = source.args[1]
                else:
                    break
            result = (source in driver.materialized and source not in pending
                      and source not in driver.filling_materialized
                      and all(visit(a) for a in value.args[1:]))
        else:
            result = value.op in _PURE and all(visit(a) for a in value.args)
        stable[value] = result
        return result
    return visit(node)
