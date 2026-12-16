"""Graph-scoped arithmetic defaults without compiler-wide fast-math."""


def sum_may_reassociate(node):
    return node.op == 'sum' and dict(node.attrs).get('order') == 'reassociated'


def weighted_terms(root, *, distribute):
    """Extract ordered (coefficient, view) pairs under the chosen arithmetic contract."""
    from .ir import as_tensor
    views = {'input', 'index', 'transpose'}
    pending, terms, expanded = [(root, None)], [], set()
    while pending:
        node, factors = pending.pop()
        if node.op in ('add', 'sub'):
            if not distribute:
                if node in expanded:
                    return ()
                expanded.add(node)
            left, right = node.args
            right_factors = (None, factors) if node.op == 'sub' else factors
            pending.append((right, right_factors))
            pending.append((left, factors))
            continue
        if node.op == 'mul':
            a, b = node.args
            if bool(a.shape) == bool(b.shape):
                return ()
            coefficient, node = (b, a) if a.shape else (a, b)
            if node.op not in views:
                if not distribute:
                    return ()
                pending.append((node, (coefficient, factors)))
                continue
        elif node.shape and node.op in views:
            coefficient = as_tensor(1.0, node.dtype)
        else:
            return ()
        # Apply inner factors first, preserving the original multiplication tree.
        while factors is not None:
            factor, factors = factors
            coefficient = coefficient * -1.0 if factor is None else factor * coefficient
        terms.append((coefficient, node))
    return terms


def product_sum(kernel):
    """Recognize reassociated FP32 products, including partial-reduction views."""
    sums = [n for n in kernel.nodes if n.op == 'sum']
    if len(sums) != 1:
        return False
    reduction = sums[0]
    if not sum_may_reassociate(reduction):
        return False
    source = reduction.args[0]
    while source.op in {'index', 'reshape', 'transpose'}:
        source = source.args[0]
    if source.op != 'mul':
        return False
    for node in kernel.nodes:
        if node.dtype.value != 'f32':
            return False
        if node.op == 'sqrt' and not node.shape and node.args == (reduction,):
            continue
        if node.op not in {'input', 'constant', 'index', 'reshape', 'transpose', 'mul', 'sum'}:
            return False
        if node.op == 'mul' and node is not source:
            return False
    return True


def standalone_root(kernel):
    from .sve_root_math import root_kind, root_input
    if len(kernel.outputs) != 1:
        return False
    root = kernel.outputs[0]
    return (root_kind(root) is not None and root_input(root).op == 'input'
            and len(root.shape) <= 2 and all(n.dtype.value == 'f32' for n in kernel.nodes))


def bounded_math(kernel):
    from .pointwise_fma import operands
    return product_sum(kernel) or standalone_root(kernel) or operands(kernel) is not None
