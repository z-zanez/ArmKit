"""Normalize loop-else into ordinary loop state and lazy conditionals."""

import ast


def counted_runtime_range(start, stop, step):
    """Normalize a bounded ascending INT32 range without overflowing its count.

    Clamp the endpoint before subtracting: a negative runtime stop must not
    wrap when the nonnegative start is subtracted. The quotient/remainder form
    also avoids overflowing the usual ``distance + step - 1`` expression.
    Other ranges retain the existing overflow-aware while representation.
    """
    from .ir import Tensor, select
    from .types import DType
    if (type(start) is not int or not 0 <= start <= 2147483647
            or type(step) is not int or not 1 <= step <= 2147483647
            or not isinstance(stop, Tensor) or stop.shape or stop.dtype != DType.I32):
        return None
    distance = select(stop > start, stop, start) - start
    count = distance if step == 1 else distance // step + (distance % step).ne(0).cast('i32')
    return start, count, step


def _assignment(name, value, location):
    node = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value)
    return ast.copy_location(node, location)


class _BreakFlag(ast.NodeTransformer):
    def __init__(self, name): self.name, self.found = name, False

    def visit_Break(self, node):
        self.found = True
        return [_assignment(self.name, ast.Constant(False), node), node]

    # Nested loops have already had their else suites lifted. Only the lifted
    # suites can break this loop; exits inside the nested body belong to it.
    def visit_For(self, node): return node
    def visit_While(self, node): return node
    def visit_FunctionDef(self, node): return node
    def visit_AsyncFunctionDef(self, node): return node


class _LoopElse(ast.NodeTransformer):
    def __init__(self): self.counter = 0

    def loop(self, node):
        node = self.generic_visit(node)
        if not node.orelse: return node
        name = '\x00loop_completed_' + str(self.counter)
        self.counter += 1
        alternative, node.orelse = node.orelse, []
        marker = _BreakFlag(name)
        body = []
        for statement in node.body:
            updated = marker.visit(statement)
            body.extend(updated if isinstance(updated, list) else [updated])
        # Retain a loop-carried value even for empty/pure bodies. Range overflow
        # ends iteration normally and must not be mistaken for a source break.
        node.body = [_assignment(name, ast.Name(id=name, ctx=ast.Load()), node), *body]
        predicate = ast.Name(id=name, ctx=ast.Load()) if marker.found else ast.Constant(True)
        conditional = ast.copy_location(ast.If(test=predicate,
                                                body=alternative, orelse=[]), alternative[0])
        return [_assignment(name, ast.Constant(True), node), node, conditional]

    visit_For = loop
    visit_While = loop

    def visit_With(self, node):
        if len(node.body) == 1 and isinstance(node.body[0], (ast.For, ast.While)) and node.body[0].orelse:
            initial, loop, conditional = self.visit(node.body[0])
            node.body = [loop]
            return [initial, node, conditional]
        return self.generic_visit(node)


def lower_loop_else(definition):
    return ast.fix_missing_locations(_LoopElse().visit(definition))
