"""FP64 intermediate pairs preserve the logical width of FP32 expressions."""

_OPS = {'constant', 'cast', 'add', 'sub', 'mul', 'div', 'sqrt', 'abs', 'fma', 'select'}


def eligible(kernel):
    wide = [n for n in kernel.semantic_nodes if n.dtype.value == 'f64']
    return bool(wide) and all(n.op in _OPS for n in wide) and all(
        n.dtype.value != 'f64' for n in (*kernel.inputs, *kernel.outputs)) and all(
        n.op in _OPS or all(a.dtype.value != 'f64' for a in n.args)
        for n in kernel.semantic_nodes)


def lower(lowerer, node, indices, axis, predicate, body, cache):
    wide = node.dtype.value == 'f64'
    narrowing = node.op == 'cast' and node.args[0].dtype.value == 'f64'
    if not wide and not narrowing:
        return None
    def operand(arg):
        shift = len(node.shape) - len(arg.shape)
        direction = axis - shift if axis >= shift else -1
        return lowerer.vector_expression(arg, indices[shift:], direction, predicate, body, cache)
    if narrowing:
        if node.dtype.value != 'f32':
            raise NotImplementedError('FP64 vector narrowing requires an explicit FP32 cast')
        return lowerer.emit(body, 'arm_f64_narrow_pair', 'vf32', predicate, *operand(node.args[0]))
    if node.op == 'constant':
        value = lowerer.emit(body, 'arm_f64_splat', 'vf64',
                             lowerer.const(body, node.attr('value'), 'f64'))
        return value, value
    args = [operand(a) for a in node.args]
    predicates = [lowerer.emit(body, 'arm_f64_split_predicate', 'vpred64', predicate, high=high)
                  for high in (False, True)]
    if node.op == 'cast':
        if node.args[0].dtype.value != 'f32':
            raise NotImplementedError('FP64 vector widening requires an explicit FP32 cast')
        return tuple(lowerer.emit(body, 'arm_f64_widen_half', 'vf64', pg, args[0], high=high)
                     for high, pg in zip((False, True), predicates))
    result = []
    for half, pg in enumerate(predicates):
        if node.op == 'select':
            cond = lowerer.emit(body, 'arm_f64_split_predicate', 'vpred64', args[0], high=bool(half))
            values = [cond, args[1][half], args[2][half]]
        else:
            values = [a[half] for a in args]
            if node.op == 'fma':
                values = [values[2], values[0], values[1]]
        result.append(lowerer.emit(body, 'arm_f64_' + node.op, 'vf64', pg, *values))
    return tuple(result)
