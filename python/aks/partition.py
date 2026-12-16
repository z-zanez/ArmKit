"""Partition a concrete expression into independent output-axis slices.

Offsets live in input bindings, not generated code. Equal-sized tasks therefore
share a child kernel. Reduction axes and block-scale boundaries are preserved.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
import math

from .indexing import decode_index
from .ir import Kernel, _rebuild, arange, input_tensor
from .diagnostics import diagnose
from .integer import INTEGER_OPS


POINTWISE = frozenset({'add', 'sub', 'mul', 'div', 'fma', 'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'select', 'cast', 'bitcast',
    'exp', 'log', 'sqrt', 'tanh', 'sin', 'cos', 'pow', 'floor', 'ceil', 'trunc', 'round_even', 'abs', 'logical_and', 'logical_or',
    'logical_xor', 'logical_not', 'broadcast_to', 'after'}) | INTEGER_OPS


def _input_view(node):
    if node.op == 'input': return True
    return node.op in {'transpose', 'index'} and _input_view(node.args[0])


def _view_array(node, inputs):
    if node.op == 'input': return inputs[node.attr('name')]
    value = _view_array(node.args[0], inputs)
    if node.op == 'transpose': return value.transpose(node.attr('axes'))
    key = decode_index(node.attr('index'))
    if node.shape: return value[key]
    if not value.ndim: return value.view()
    # NumPy integer indexing returns a scalar; retain a zero-dimensional view.
    slices = tuple(slice(i % size, i % size + 1) for i, size in zip(key, value.shape))
    return value[slices].reshape(())


def _broadcast_axis(node, arg, axis):
    mapped = axis - len(node.shape) + len(arg.shape)
    return mapped if mapped >= 0 and arg.shape[mapped] != 1 else None


def _reduction_axis(node, axis):
    reduced = node.attr('axis')
    if node.attr('keepdims'):
        if axis == reduced:
            raise NotImplementedError('cannot partition a reduced dimension')
        return axis
    return axis + (axis >= reduced)


def _matmul_axes(node, axis):
    rank = len(node.shape)
    if axis == rank - 2: return (len(node.args[0].shape) - 2, None)
    if axis == rank - 1: return (None, len(node.args[1].shape) - 1)
    return tuple(_broadcast_axis(node, arg, axis) for arg in node.args)


def _reshape_ratio(node, axis):
    if axis != 0 or not node.args[0].shape:
        raise NotImplementedError('computed reshape partitioning requires a leading axis')
    outer = math.prod(node.shape[1:])
    inner = math.prod(node.args[0].shape[1:])
    if not outer or not inner:
        raise NotImplementedError('zero-volume reshape partitioning requires a separate layout plan')
    divisor = math.gcd(outer, inner)
    return outer // divisor, inner // divisor


def _window_sum(node):
    if (node.op != 'sum' or node.attr('axis') != 1 or node.attr('keepdims')
            or dict(node.attrs).get('order') != 'reassociated' or node.dtype.value != 'f32'):
        return False
    source = node.args[0]
    return (source.op == 'window' and len(source.args[0].shape) == 1
            and source.attr('axis') == 0 and source.attr('dilation') == 1
            and source.attr('stride') == source.attr('size')
            and source.attr('padding')[0] == 0
            and 0 <= source.attr('padding')[1] < source.attr('size'))


@lru_cache(maxsize=None)
@diagnose('partitioning')
def _grain(node, axis):
    if axis == 0 and _window_sum(node):
        window = node.args[0]
        source_grain = _grain(window.args[0], 0)
        return source_grain // math.gcd(source_grain, window.attr('size'))
    if node.op == 'arange': return 1
    if _input_view(node): return 1
    if node.op in POINTWISE:
        return math.lcm(*( _grain(arg, mapped) for arg in node.args
            if (mapped := _broadcast_axis(node, arg, axis)) is not None))
    if node.op == 'transpose': return _grain(node.args[0], node.attr('axes')[axis])
    if node.op == 'cumsum':
        if axis == node.attr('axis'):
            raise NotImplementedError('cannot partition across an ordered scan dependency')
        return _grain(node.args[0], axis)
    if node.op in {'sum', 'min', 'max', 'argmax', 'argmin'}:
        return _grain(node.args[0], _reduction_axis(node, axis))
    if node.op in {'order_values', 'order_indices'}:
        if axis == node.attr('axis'): raise NotImplementedError('cannot partition an ordering axis')
        return _grain(node.args[0], axis)
    if node.op == 'reshape':
        p, q = _reshape_ratio(node, axis)
        grain = _grain(node.args[0], 0)
        return q * grain // math.gcd(p, grain)
    if node.op == 'matmul': return _grain(node.args[axis], axis)
    if node.op == 'batched_matmul':
        return math.lcm(*(_grain(arg, mapped) for arg, mapped in zip(node.args, _matmul_axes(node, axis))
                          if mapped is not None))
    if node.op == 'block_scaled_matmul':
        block = node.attr('block')[axis]
        return math.lcm(_grain(node.args[axis], axis), block * _grain(node.args[axis + 2], axis))
    if node.op == 'gather':
        return math.lcm(*( _grain(arg, mapped) for arg in node.args[1:]
            if (mapped := _broadcast_axis(node, arg, axis)) is not None))
    raise NotImplementedError(f'{node.op} requires a separate parallel dependency/layout plan')


@dataclass(frozen=True)
class InputBinding:
    name: str
    view: object
    axis: object = None
    start: int = 0
    stop: int = 0

    def resolve(self, inputs):
        value = _view_array(self.view, inputs)
        if self.axis is None: return value
        key = [slice(None)] * value.ndim
        key[self.axis] = slice(self.start, self.stop)
        return value[tuple(key)]


@dataclass(frozen=True)
class PartitionTask:
    start: int
    stop: int
    kernel: Kernel
    bindings: tuple
    bounds: tuple = ()

    def bind(self, inputs):
        return {binding.name: binding.resolve(inputs) for binding in self.bindings}


@dataclass(frozen=True)
class PartitionPlan:
    kernel: Kernel
    tasks: tuple
    alignment: int
    task_rows: int
    axis: int = 0
    task_shape: tuple = ()

    def output_view(self, array, task):
        if task.bounds:
            return array[tuple(slice(start, stop) for start, stop in task.bounds)]
        key = [slice(None)] * array.ndim
        key[self.axis] = slice(task.start, task.stop)
        return array[tuple(key)]

    def output_offset(self, shape, task):
        if task.bounds:
            return sum(start * math.prod(shape[axis+1:])
                       for axis, (start, _) in enumerate(task.bounds))
        return task.start * math.prod(shape[self.axis+1:])

    def to_dict(self):
        if self.task_shape:
            return {'kind': 'output-grid', 'alignment': list(self.alignment),
                'task_shape': list(self.task_shape), 'tasks': [
                    {'bounds': [list(b) for b in task.bounds], 'kernel_digest': task.kernel.digest,
                     'bindings': [{'name': b.name, 'axis': b.axis, 'start': b.start, 'stop': b.stop,
                         'view': Kernel('binding', b.view).to_dict()} for b in task.bindings]}
                    for task in self.tasks]}
        return {'kind': 'output-axis-slices' if self.axis else 'leading-output-slices',
            **({'axis': self.axis} if self.axis else {}), 'alignment': self.alignment,
            'task_rows': self.task_rows, 'tasks': [
                {'start': task.start, 'stop': task.stop, 'kernel_digest': task.kernel.digest,
                 'bindings': [{'name': b.name, 'axis': b.axis, 'start': b.start, 'stop': b.stop,
                     'view': Kernel('binding', b.view).to_dict()} for b in task.bindings]}
                for task in self.tasks]}


class _Rewrite:
    def __init__(self, *, preserve_terminal_views=True):
        self.bindings, self.memo = [], {}
        self.preserve_terminal_views = preserve_terminal_views
        self.depth = 0

    def _input(self, node, axis=None, start=0, stop=0):
        name = f'task_input_{len(self.bindings)}'
        self.bindings.append(InputBinding(name, node, axis, start, stop))
        shape = list(node.shape)
        if axis is not None: shape[axis] = stop - start
        return input_tensor(name, shape, node.dtype)

    @diagnose('partitioning', argument=1)
    def whole(self, node, *, allow_computed=False):
        key = (node, None)
        if key not in self.memo:
            if _input_view(node): value = self._input(node)
            elif node.op in {'constant', 'arange'}: value = node
            elif node.op in POINTWISE | {'reshape', 'transpose', 'assertion'} or allow_computed:
                value = _rebuild(node.op, tuple(self.whole(a, allow_computed=allow_computed or node.op == 'assertion') for a in node.args),
                                 dict(node.attrs), node.dtype)
            else:
                raise NotImplementedError(f'shared computed {node.op} requires staged execution')
            self.memo[key] = replace(value, source=node.source)
        return self.memo[key]

    def part(self, node, axis, start, stop):
        if axis == 0 and _window_sum(node):
            key = node, axis, start, stop
            if key not in self.memo:
                window = node.args[0]
                source, width = window.args[0], window.attr('size')
                begin, end = start * width, min(stop * width, source.shape[0])
                if stop != start + 1 or not begin < end:
                    raise NotImplementedError('ragged window sums require one nonempty output per task')
                values = self.part(source, 0, begin, end)
                self.memo[key] = replace(values.sum(0, keepdims=True, order='reassociated'), source=node.source)
            return self.memo[key]
        terminal = self.depth == 0
        self.depth += 1
        try:
            # Retain terminal layout work for materialization lowering. Inner
            # expression views still become ordinary bound input descriptors.
            if (self.preserve_terminal_views and terminal and node.op == 'transpose'
                    and len(node.shape) == 2 and node.dtype.value == 'f32'
                    and _input_view(node)):
                key = (node, axis, start, stop)
                if key not in self.memo:
                    axes = node.attr('axes')
                    source = self._part(node.args[0], axes[axis], start, stop)
                    self.memo[key] = replace(source.transpose(*axes), source=node.source)
                return self.memo[key]
            return self._part(node, axis, start, stop)
        finally:
            self.depth -= 1

    @diagnose('partitioning', argument=1)
    def _part(self, node, axis, start, stop):
        key = (node, axis, start, stop)
        if key in self.memo: return self.memo[key]
        attrs = dict(node.attrs)
        if _input_view(node): value = self._input(node, axis, start, stop)
        elif node.op == 'arange':
            origin, step = attrs['start'], attrs['step']
            value = arange(origin+start*step, origin+stop*step, step) if start != stop else arange(0)
        elif node.op in POINTWISE | {'gather'}:
            args = []
            for index, arg in enumerate(node.args):
                mapped = _broadcast_axis(node, arg, axis)
                # An extent-one output creates only one task along this axis:
                # its singleton computed operand is not shared across tasks.
                args.append(self.whole(arg, allow_computed=node.shape[axis] == 1 or (node.op == 'after' and index == 0))
                            if mapped is None or (node.op == 'gather' and index == 0)
                            else self.part(arg, mapped, start, stop))
            if node.op == 'broadcast_to':
                shape = list(node.shape)
                shape[axis] = stop - start
                attrs['shape'] = tuple(shape)
            value = _rebuild(node.op, tuple(args), attrs, node.dtype)
        elif node.op == 'transpose':
            value = self.part(node.args[0], attrs['axes'][axis], start, stop).transpose(*attrs['axes'])
        elif node.op in {'sum', 'max', 'min', 'argmax', 'argmin'}:
            source = self.part(node.args[0], _reduction_axis(node, axis), start, stop)
            value = _rebuild(node.op, (source,), attrs, node.dtype)
        elif node.op in {'order_values', 'order_indices'}:
            source = self.part(node.args[0], axis, start, stop)
            value = _rebuild(node.op, (source,), attrs, node.dtype)
        elif node.op == 'cumsum':
            source = self.part(node.args[0], axis, start, stop)
            value = _rebuild(node.op, (source,), attrs, node.dtype)
        elif node.op == 'reshape':
            p, q = _reshape_ratio(node, axis)
            if start * p % q or stop * p % q:
                raise ValueError('task boundary cuts a reshape row')
            source = self.part(node.args[0], 0, start * p // q, stop * p // q)
            value = source.reshape((stop - start, *node.shape[1:]))
        elif node.op == 'batched_matmul':
            args = tuple(self.part(arg, mapped, start, stop) if mapped is not None else self.whole(arg)
                         for arg, mapped in zip(node.args, _matmul_axes(node, axis)))
            value = _rebuild(node.op, args, attrs, node.dtype)
        elif node.op in {'matmul', 'block_scaled_matmul'}:
            args = [self.part(arg, axis, start, stop) if i == axis else self.whole(arg)
                    for i, arg in enumerate(node.args[:2])]
            if node.op == 'block_scaled_matmul':
                block = attrs['block'][axis]
                if start % block: raise ValueError('task boundary cuts a quantization block')
                args.extend(self.part(arg, axis, start // block, (stop + block - 1) // block)
                    if i == axis else self.whole(arg) for i, arg in enumerate(node.args[2:]))
            value = _rebuild(node.op, tuple(args), attrs, node.dtype)
        else:
            raise NotImplementedError(f'{node.op} requires a separate parallel dependency/layout plan')
        self.memo[key] = replace(value, source=node.source)
        return self.memo[key]


def _bound_input(binding):
    if binding.axis is None:
        return binding.view
    key = [slice(None)] * len(binding.view.shape)
    key[binding.axis] = slice(binding.start, binding.stop)
    return binding.view[tuple(key)]


def _compose_view(node, previous):
    if node.op == 'input':
        return _bound_input(previous[node.attr('name')])
    if node.op not in ('index', 'transpose'):
        raise ValueError('grid bindings require input views')
    return replace(_rebuild(node.op, tuple(_compose_view(arg, previous) for arg in node.args),
                            dict(node.attrs), node.dtype), source=node.source)


def _partition_grid(kernel, schedule, *, preserve_terminal_views=True):
    shape = kernel.outputs[0].shape
    if len(schedule.task_shape) != len(shape):
        raise ValueError('task_shape must match output rank')
    if any(node.shape != shape for node in kernel.outputs):
        raise NotImplementedError('grid outputs must share their shape')
    axes = [i for i, width in enumerate(schedule.task_shape) if width]
    alignment = [1] * len(shape)
    try:
        for axis in axes:
            alignment[axis] = math.lcm(*(_grain(node, axis) for node in kernel.outputs))
            if schedule.task_shape[axis] % alignment[axis]:
                raise ValueError(f'task_shape axis {axis} must align to {alignment[axis]}')
    finally:
        _grain.cache_clear()
    domains = []
    for size, width in zip(shape, schedule.task_shape):
        domains.append([(start, min(start+width, size)) for start in range(0, size, width)]
                       if width and size else [(0, size)])
    tasks = []
    for bounds in product(*domains):
        outputs, bindings = kernel.outputs, None
        for axis in axes:
            start, stop = bounds[axis]
            rewrite = _Rewrite(preserve_terminal_views=preserve_terminal_views)
            outputs = tuple(rewrite.part(node, axis, start, stop) for node in outputs)
            current = tuple(rewrite.bindings)
            if bindings is not None:
                previous = {binding.name: binding for binding in bindings}
                current = tuple(replace(binding, view=_compose_view(binding.view, previous))
                                for binding in current)
            bindings = current
        child = Kernel(kernel.name+'_task', outputs, locations=kernel.locations)
        tasks.append(PartitionTask(bounds[0][0], bounds[0][1], child, bindings, tuple(bounds)))
    return PartitionPlan(kernel, tuple(tasks), tuple(alignment), 0, task_shape=schedule.task_shape)


@diagnose('partitioning')
def partition(kernel, schedule, *, preserve_terminal_views=True):
    if schedule.threads < 2: raise ValueError('partitioning requires multiple threads')
    if any(type(d) is not int for node in kernel.nodes for d in node.shape):
        raise ValueError('specialize symbolic shapes before partitioning')
    from .column_projection import partition_columns
    columns = partition_columns(kernel, schedule)
    if columns is not None:
        return columns
    from .affine_partition import partition_affine, partition_weighted
    weighted=partition_weighted(kernel,schedule)
    if weighted is not None:
        return weighted
    affine = partition_affine(kernel, schedule)
    if affine is not None:
        return affine
    if any(not node.shape for node in kernel.outputs):
        raise NotImplementedError('scalar outputs require a parallel reduction plan')
    if schedule.task_shape:
        return _partition_grid(kernel, schedule, preserve_terminal_views=preserve_terminal_views)
    axis = schedule.task_axis
    if any(axis >= len(node.shape) for node in kernel.outputs):
        raise ValueError('task_axis exceeds output rank')
    extent = kernel.outputs[0].shape[axis]
    if any(node.shape[axis] != extent for node in kernel.outputs):
        raise NotImplementedError('parallel outputs must share the partitioned extent')
    # A per-plan cache bounds graph retention to this compilation request.
    try:
        alignment = math.lcm(*(_grain(node, axis) for node in kernel.outputs))
    finally:
        _grain.cache_clear()
    if schedule.task_rows and schedule.task_rows % alignment:
        raise ValueError(f'task_rows must be a multiple of dependency alignment {alignment}')
    rows = schedule.task_rows or max(alignment,
        ((extent + schedule.threads * 4 - 1) // (schedule.threads * 4) + alignment - 1) // alignment * alignment)
    if (not schedule.task_rows and schedule.matrix_engine == 'sme'
            and len(kernel.outputs) == 1 and kernel.outputs[0].op == 'matmul'
            and kernel.outputs[0].dtype.value == 'f64'):
        # Full-K private packing duplicates the unsplit operand per task.
        # One tile-aligned wave bounds that duplication by the worker count.
        grain = math.lcm(alignment, schedule.tile[axis])
        rows = max(grain, (extent + schedule.threads*grain - 1)//(schedule.threads*grain)*grain)
    if schedule.task_policy == 'caller' and not schedule.task_rows:
        rows = max(alignment, (extent + alignment - 1) // alignment * alignment)
    tasks = []
    # Compile one empty child as well: empty shapes must not bypass legality checks.
    for start in range(0, extent, rows) if extent else (0,):
        stop = min(start + rows, extent)
        rewrite = _Rewrite(preserve_terminal_views=preserve_terminal_views)
        child = Kernel(kernel.name + '_task', tuple(rewrite.part(n, axis, start, stop) for n in kernel.outputs),
                       locations=kernel.locations)
        tasks.append(PartitionTask(start, stop, child, tuple(rewrite.bindings)))
    return PartitionPlan(kernel, tuple(tasks), alignment, rows, axis)
