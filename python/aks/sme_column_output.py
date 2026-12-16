"""View requirements for FP32 SME epilogues."""


def linear_epilogue(kernel, lanes, layout):
    """Preserve matrix traversal when the final view only splits linear positions."""
    from dataclasses import replace
    from functools import lru_cache
    from .composition import _matrix_input_view
    from .ir import Kernel

    output = kernel.outputs[0]
    if len(output.shape) < 3:
        return None
    value = output
    while value.op in ('reshape', 'transpose'):
        if value.op == 'transpose':
            active = tuple(i for i in value.attr('axes') if value.args[0].shape[i] != 1)
            if active != tuple(sorted(active)):
                return None
        value = value.args[0]
    if len(value.shape) != 2 or value.op == 'matmul':
        return None
    products = [n for n in kernel.nodes if n.op == 'matmul']
    if len(products) != 1 or products[0].shape != value.shape:
        return None
    # Single ZA row band and shallow products pay most for a second output pass.
    rows, cols = value.shape
    if rows > lanes or products[0].args[0].shape[1] > 2 * lanes:
        return None
    # A strided store must not span a discontinuity in the destination.
    if layout != 'contiguous' and cols != output.shape[-1] and (
            cols % lanes or output.shape[-1] % lanes):
        return None
    @lru_cache(None)
    def remap(node):
        if node.op == 'matmul' or not node.args:
            return node
        if node.op == 'reshape':
            view = _matrix_input_view(node, {}, set())
            if view is not None:
                return view
        return replace(node, args=tuple(remap(a) for a in node.args))

    return Kernel(kernel.name, remap(value))


def transposed_product(output):
    """Prove that output[..., i] enumerates rows of a single product column."""
    node = output
    axes = tuple(range(len(output.shape)))
    while node.op == 'transpose':
        axes = tuple(node.attr('axes')[i] for i in axes)
        node = node.args[0]
    source = node.args[0] if node.op == 'reshape' else node
    if (source.op != 'matmul' or source.dtype.value != 'f32'
            or node.shape[0:1] != source.shape[:1] or axes[-1:] != (0,)):
        return None
    # Splitting the column index is legal only if its linear order survives.
    active = tuple(i for i in range(1, len(node.shape)) if node.shape[i] != 1)
    if tuple(i for i in axes[:-1] if node.shape[i] != 1) == active:
        return source
    return None


def column_epilogue_views(output, dot):
    """Return input views, or None for expressions requiring a row traversal."""
    views, visited = [], set()
    allowed = {'add', 'sub', 'mul', 'div', 'fma', 'lt', 'gt', 'le', 'ge', 'eq', 'ne',
               'select', 'sqrt', 'abs', 'floor', 'ceil', 'trunc', 'round_even'}

    def visit(node):
        if node in visited or node is dot:
            return True
        visited.add(node)
        if node.op == 'constant':
            return True
        if node.op in {'input', 'transpose', 'index'}:
            views.append(node)
            return True
        return node.op in allowed and all(visit(arg) for arg in node.args)

    if output.shape != dot.shape or output.dtype.value != 'f32' or not visit(output):
        return None
    return tuple(views)
