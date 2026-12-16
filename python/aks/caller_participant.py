"""Uniform compiler-owned waves between existing caller boundaries."""

_PURE = {'input', 'constant', 'index', 'reshape', 'transpose', 'add', 'sub',
         'mul', 'div', 'neg', 'abs', 'sqrt', 'rsqrt', 'exp', 'sum', 'max', 'min', 'matmul'}


def _equal_work(children, workers):
    if workers < 2 or not children or len(children) % workers:
        return False
    signatures = []
    for child in children:
        if any(node.dtype.value != 'f32' or node.op not in _PURE
               or any(type(size) is not int or size <= 0 for size in node.shape) for node in child.nodes):
            return False
        if not any(node.op not in ('input', 'constant', 'index', 'reshape', 'transpose') for node in child.nodes):
            return False
        signatures.append(tuple(sorted((node.op, node.shape,
            str(dict(node.attrs).get('order', ''))) for node in child.nodes)))
    return all(signature == signatures[0] for signature in signatures)


def _reduction_signature(kernel):
    if len(kernel.outputs) != 1 or kernel.outputs[0].op != 'sum':
        return None
    result = kernel.outputs[0]
    if dict(result.attrs).get('order') != 'reassociated' or result.attr('axis') != 0:
        return None
    source = result.args[0]
    if len(source.shape) != 1 or type(source.shape[0]) is not int or source.shape[0] <= 1:
        return None
    extent = source.shape[0]
    index = {node: i for i, node in enumerate(kernel.nodes)}
    signature = []
    for node in kernel.nodes:
        if node.dtype.value != 'f32' or node.op not in {'input', 'constant', 'add', 'sub', 'mul', 'abs', 'sum'}:
            return None
        if node.shape == (extent,):
            shape = ('extent',)
        elif node.shape in ((), (1,)):
            shape = node.shape
        else:
            return None
        attrs = tuple((key, value) for key, value in node.attrs if not (node.op == 'input' and key == 'name'))
        signature.append((node.op, shape, attrs, tuple(index[arg] for arg in node.args)))
    return extent, tuple(signature)


def _uniform(children, workers):
    if _equal_work(children, workers):
        return True
    if workers < 2 or len(children) != workers:
        return False
    signatures = [_reduction_signature(child) for child in children]
    if any(value is None for value in signatures):
        return False
    full, body = signatures[0]
    if any(value != (full, body) for value in signatures[:-1]):
        return False
    tail, last_body = signatures[-1]
    # The caller owns one short final partition, with bounded work imbalance.
    return last_body == body and tail <= full and 16 * tail >= 15 * full


def prepared_participants(stages, policies, workers):
    from .parallel import PreparedLaunch
    from .runtime import PreparedCall

    def caller(index):
        return policies[index] == 'caller' and len(stages[index]) == 1 and type(stages[index][0]) is PreparedCall

    selected = set()
    for index, stage in enumerate(stages[:-1]):
        if len(stage) != 1 or not caller(index + 1) or (index and not caller(index - 1)):
            continue
        launch = stage[0]
        if (policies[index] != 'caller' or type(launch) is not PreparedLaunch
                or launch._policy_value != 0 or hasattr(launch._batch, '_native_stages')):
            continue
        children = launch.executable.children
        if len(launch._batch._tasks) == len(children) and _uniform(tuple(c.kernel for c in children), workers):
            selected.add(id(launch))
    return selected


def exported_participants(bundle, operators, calls, groups, workers):
    def caller(index):
        group = groups[index]
        if group['policy'] != 2 or len(group['pieces']) != 1:
            return False
        piece, = group['pieces']
        operator_index = calls[piece['call']]['operator']
        manifest = bundle._operators[operator_index].manifest
        stages = operators[operator_index]['stages']
        return (manifest['version'] == 1 and manifest['kind'] == 'serial'
                and len(manifest['children']) == 1 and len(stages) == 1
                and stages[0]['policy'] == 2 and stages[0]['count'] == 1
                and piece['first'] == 0 and piece['count'] == 1 and piece['policy'] == 2)

    selected = set()
    for index, group in enumerate(groups[:-1]):
        if (group['policy'] != 0 or len(group['pieces']) != 1 or not caller(index + 1)
                or (index and not caller(index - 1))):
            continue
        piece, = group['pieces']
        operator_index = calls[piece['call']]['operator']
        operator = bundle._operators[operator_index]
        manifest, stages = operator.manifest, operators[operator_index]['stages']
        if (manifest['version'] != 1 or manifest['kind'] != 'parallel' or len(stages) != 1
                or stages[0]['policy'] != 0 or piece['first'] != 0 or piece['policy'] != 0):
            continue
        children = tuple(operator._kernels[key] for key in manifest['children'])
        if piece['count'] == stages[0]['count'] == len(children) and _uniform(children, workers):
            selected.add(index)
    return selected
