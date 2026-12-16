"""Structural admission for a static launch with one independent short task."""
import math


_VIEWS = {'input', 'constant', 'index', 'reshape', 'transpose'}
_ARITHMETIC = {'add', 'sub', 'mul', 'div', 'neg', 'abs', 'sqrt', 'rsqrt', 'exp', 'sum', 'max', 'min'}


def _work(kernel):
    if any(node.dtype.value != 'f32' or node.op not in _VIEWS | _ARITHMETIC for node in kernel.nodes):
        return None
    terms = [node for node in kernel.nodes if node.op in _ARITHMETIC]
    if not terms:
        return None
    signature = tuple(sorted((node.op, node.dtype.value, str(dict(node.attrs).get('order', ''))) for node in terms))
    volume = sum(math.prod(node.args[0].shape if node.op in ('sum', 'max', 'min') else node.shape)
                 for node in terms)
    return signature, volume


def _uniform_companion(children, companion, workers):
    if workers < 2 or not children or len(children) % workers:
        return False
    costs = [_work(child) for child in children]
    tail = _work(companion)
    if tail is None or any(cost is None or cost != costs[0] for cost in costs):
        return False
    return tail[0] == costs[0][0] and 8 * tail[1] <= costs[0][1] * (len(children) // workers)


def prepared_companion(stage, workers):
    from .parallel import PreparedLaunch
    from .runtime import PreparedCall

    if len(stage) != 2:
        return False
    launch, companion = stage
    if type(launch) is not PreparedLaunch or not isinstance(companion, PreparedCall):
        return False
    if hasattr(launch._batch, '_native_stages') or launch._policy_value != 0:
        return False
    tasks, children = launch._batch._tasks, launch.executable.children
    if len(tasks) != len(children):
        return False
    return _uniform_companion(tuple(child.kernel for child in children), companion.executable.kernel, workers)


def exported_companion(bundle, operators, calls, group, workers):
    if group['policy'] != 1 or len(group['pieces']) != 2:
        return False
    first, last = group['pieces']
    left_index, right_index = (calls[piece['call']]['operator'] for piece in (first, last))
    left, right = bundle._operators[left_index], bundle._operators[right_index]
    lm, rm = left.manifest, right.manifest
    if lm['version'] != 1 or rm['version'] != 1 or lm['kind'] != 'parallel' or rm['kind'] == 'parallel':
        return False
    ls, rs = operators[left_index]['stages'], operators[right_index]['stages']
    if len(ls) != 1 or len(rs) != 1 or ls[0]['policy'] != 0:
        return False
    count = len(lm['children'])
    if (first['first'] != 0 or first['count'] != count or first['policy'] != 0
            or ls[0]['count'] != count or last['first'] != 0 or last['count'] != 1
            or rs[0]['count'] != 1 or len(rm['children']) != 1):
        return False
    return _uniform_companion(tuple(left._kernels[key] for key in lm['children']), right.kernel, workers)
