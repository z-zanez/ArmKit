"""Lower loop returns to private state and nearest-loop exit propagation."""

import ast


RETURNED = '\x00returned'
PAYLOAD = '\x00return_payload'
CONTEXT = '\x00return_context'


def _contains_return(statements):
    return any(isinstance(n, ast.Return) for statement in statements for n in ast.walk(statement))


class _LoopReturns(ast.NodeTransformer):
    def __init__(self): self.depth = 0

    def visit_Return(self, node):
        if not self.depth: return node
        assignment = ast.copy_location(ast.Assign(
            targets=[ast.Name(id=PAYLOAD, ctx=ast.Store())], value=node.value), node)
        assignment.aks_return_capture = True
        flag = ast.copy_location(ast.Assign(
            targets=[ast.Name(id=RETURNED, ctx=ast.Store())], value=ast.Constant(True)), node)
        return [assignment, flag, ast.copy_location(ast.Break(), node)]

    def loop(self, node):
        returning = _contains_return(node.body)
        self.depth += 1
        node = self.generic_visit(node)
        self.depth -= 1
        if not returning: return node
        if self.depth:
            exit_node = ast.Break()
        else:
            exit_node = ast.Return(value=ast.Name(id=PAYLOAD, ctx=ast.Load()))
            exit_node.aks_return_forward = True
        continuation = ast.If(test=ast.Name(id=RETURNED, ctx=ast.Load()),
                              body=[exit_node], orelse=[])
        return [node, ast.copy_location(continuation, node)]

    visit_For = loop
    visit_While = loop

    def visit_With(self, node):
        if len(node.body) == 1 and isinstance(node.body[0], (ast.For, ast.While)):
            result = self.visit(node.body[0])
            if isinstance(result, list):
                node.body = [result[0]]
                return [node, *result[1:]]
            node.body = [result]
            return node
        return self.generic_visit(node)


def lower_loop_returns(definition):
    enabled = any(isinstance(n, (ast.For, ast.While)) and _contains_return(n.body)
                  for n in ast.walk(definition))
    if not enabled: return definition, False
    return ast.fix_missing_locations(_LoopReturns().visit(definition)), True


class ReturnContext:
    """Infer metadata on a discarded trace; never use a return expression as initial state."""
    def __init__(self, probing=True):
        self.probing, self.types, self.schema = probing, None, None

    def capture(self, value):
        from .frontend import _flatten, _scalar
        from .source_memory import is_reference
        flat, schema = _flatten(value)
        if not flat: raise TypeError('kernel return must not be empty')
        if any(is_reference(n) for n in flat):
            raise TypeError('loop return values must be tensors, not buffer references')
        types = tuple(n.type for n in flat)
        if self.types is None: self.types, self.schema = types, schema
        elif self.types != types or self.schema != schema:
            raise TypeError('return paths must have matching structures, shapes and dtypes')
        return _scalar(0) if self.probing else value

    def initial(self):
        from .frontend import _restore
        from .ir import as_tensor
        if self.types is None: raise ValueError('kernel function must return a value')
        values = (as_tensor(False if t.dtype.value == 'bool' else 0, t.dtype).broadcast_to(t.shape)
                  for t in self.types)
        return _restore(self.schema, iter(values))
