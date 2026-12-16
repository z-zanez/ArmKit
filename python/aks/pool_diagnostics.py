"""Resolve source assertions only after a native pool execution fails."""

import ctypes

from .assertions import assertion_messages


def _records(owner):
    from .runtime import PreparedCall
    if isinstance(owner, PreparedCall):
        yield owner
    elif isinstance(owner, (tuple, list)):
        for call in owner:
            yield from _records(call)
    elif hasattr(owner, '_batch'):
        yield from _records(owner._batch)
    else:
        yield from _records(getattr(owner, '_calls', getattr(owner, '_retained', ())))


def _loop_function(nodes, index):
    # Build a template-sized index, never enumerate loop iterations.
    stack = [(1, [], 0)]
    for node in nodes:
        if node.kind == 1:
            stack.append((node.count, [], 0))
        elif node.kind == 2:
            count, body, size = stack.pop()
            parent_count, parent, total = stack[-1]
            parent.append((count * size, body, size))
            stack[-1] = (parent_count, parent, total + count * size)
        else:
            count, body, total = stack[-1]
            body.append((node.task_count, node, None))
            stack[-1] = (count, body, total + node.task_count)
    _, body, total = stack[0]
    if not 0 <= index < total:
        return None
    while True:
        for size, value, period in body:
            if index >= size:
                index -= size
            elif period is None:
                return value.tasks[index].task.function
            else:
                index %= period
                body = value
                break
        else:
            return None


def _failure_records(owner, index):
    from .grid_launch import PreparedCompactGrid
    from .loop import PreparedLoop, PreparedRegions
    if isinstance(owner, (tuple, list)):
        return _records(owner[index]) if 0 <= index < len(owner) else ()
    if isinstance(owner, PreparedRegions):
        # The region ABI exposes its index and inner status, not the inner task.
        return _records(owner.loops[index]) if 0 <= index < len(owner.loops) else ()
    if isinstance(owner, PreparedCompactGrid):
        return _records(owner._calls[index % len(owner._calls)]) if 0 <= index < owner.task_count else ()
    if isinstance(owner, PreparedLoop):
        function = _loop_function(owner._nodes, index)
    elif hasattr(owner, '_tasks'):
        function = owner._tasks[index].function if 0 <= index < len(owner._tasks) else None
    else:
        function = None
        for stage in getattr(owner, '_native_stages', ()):
            if 0 <= index < stage.count:
                function = stage.tasks[index].function
                break
            index -= stage.count
    return (record for record in _records(owner) if function is not None and
            ctypes.cast(record.executable._call, ctypes.c_void_p).value == function)


def execution_error(status, result, owner):
    """Keep PoolError fields; omit ambiguous, unknown or infrastructure diagnostics."""
    from .pool import PoolError
    message = None
    if (status == 3 and result is not None and result.failed_task != (1 << 64) - 1
            and 0x40000000 <= result.task_status <= 0x7fffffff):
        messages = set()
        for record in _failure_records(owner, result.failed_task):
            kernel = getattr(record.executable, 'kernel', None)
            value = assertion_messages(kernel).get(result.task_status) if kernel is not None else None
            if value is not None:
                messages.add(value)
        if len(messages) == 1:
            message = messages.pop()
    return PoolError(status, result, assertion_message=message)
