"""Batch address binding and packing lifetimes around existing SME programs."""

from dataclasses import dataclass, replace
import math

from .arm import ArmViewLowerer
from .ir import Kernel, _rebuild, input_tensor
from .lowering import Instruction, Value
from .output_layout import lower_output_views
from .partition import _input_view
from .preparation import PreparationRegion, validate_preparations
from .schedule import Schedule
from .sme_outline import coalesce_preparation, ordinary_driver
from .transforms import common_subexpressions


# Address operands are in source elements except source_words, which uses bytes.
_INPUT_ADDRESS = {'load': (0, False), 'pack_load4': (0, False),
                  'pack_load16bytes': (0, True), 'pack_load8halfs': (0, False),
                  'pack_copy4bytes': (1, True), 'arm_packed_load': (2, False),
                  'arm_integer_load': (2, False), 'arm_half_load': (2, False),
                  'arm_source_words': (1, True), 'arm_source_halfs': (1, False),
                  'arm_gather': (4, False)}
_OUTPUT_ADDRESS = {'store': 0, 'arm_store': 1, 'arm_store_i32': 1}
_POINTWISE = {'add', 'sub', 'mul', 'div', 'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'select', 'cast', 'sqrt', 'abs', 'floor', 'ceil', 'trunc', 'round_even'}


@dataclass(frozen=True)
class BatchBinding:
    name: str
    view: object
    axes: tuple


def slice_graph(kernel, *, fold_rows=False):
    """Build one matrix graph and retain exact views into original input tensors."""
    if len(kernel.outputs) != 1:
        raise NotImplementedError('SME batches require one matrix-shaped output')
    products = [n for n in kernel.nodes if n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
    if len(products) != 1 or products[0].op != 'batched_matmul':
        raise NotImplementedError('SME batches require one batched matrix product')
    dot, output = products[0], kernel.outputs[0]
    if output.shape != dot.shape:
        raise NotImplementedError('SME batch epilogues must preserve product shape')
    batch_shape = dot.shape[:-3] if fold_rows else dot.shape[:-2]
    bindings, memo = [], {}

    def rewrite(node):
        if node in memo: return memo[node]
        if _input_view(node):
            view = node
            if fold_rows and len(node.shape) > 2:
                # With M=1, batch and output row coordinates are identical.
                # Index the original view so its batch stride need not be dense.
                view = node[..., 0, :] if node.shape[-3] != 1 else node[..., 0, :, :]
            prefix = view.shape[:-2]
            if len(prefix) > len(batch_shape):
                raise ValueError('input view has excess batch axes')
            axes = tuple(None if size == 1 else len(batch_shape)-len(prefix)+axis
                         for axis, size in enumerate(prefix))
            if any(axis is not None and prefix[i] != batch_shape[axis] for i, axis in enumerate(axes)):
                raise ValueError('input view does not broadcast to product batches')
            name = 'batch_input_' + str(len(bindings))
            result = input_tensor(name, view.shape[-2:], node.dtype)
            bindings.append(BatchBinding(name, view, axes))
        elif node is dot:
            result = rewrite(node.args[0]) @ rewrite(node.args[1])
        elif node.op == 'constant':
            result = node
        elif node.op in _POINTWISE:
            result = _rebuild(node.op, tuple(rewrite(arg) for arg in node.args), dict(node.attrs), node.dtype)
        else:
            raise NotImplementedError('SME batch epilogue does not support ' + node.op)
        memo[node] = replace(result, source=node.source)
        return memo[node]

    child = Kernel(kernel.name + '_matrix', rewrite(output), locations=kernel.locations)
    named = {b.name: b for b in bindings}
    return child, tuple(named[node.attr('name')] for node in child.inputs)


class BatchLowerer(ArmViewLowerer):
    def value(self, dtype):
        self.counter += 1
        return Value('batch_v' + str(self.counter), dtype)

    def binding_offset(self, binding, coordinates, body):
        prefix = tuple(self.const(body, 0) if axis is None else coordinates[axis] for axis in binding.axes)
        if any(value is None for value in prefix):
            raise ValueError('preparation placed before its batch dependency')
        suffix = tuple(self.const(body, 0) for _ in binding.view.shape[len(prefix):])
        return self.view_offset(binding.view, prefix + suffix, body)

    def output_offset(self, coordinates, body):
        position = self.const(body, 0)
        for axis, coordinate in enumerate(coordinates):
            position = self.binary(body, 'add', position, self.binary(body, 'mul', coordinate,
                                   self.const(body, math.prod(self.kernel.outputs[0].shape[axis+1:]))))
        return position

    def rewrite(self, instructions, coordinates):
        result = []
        for ins in instructions:
            attrs, args = dict(ins.attrs), list(ins.args)
            if ins.op == 'stride':
                binding, axis = self.child_strides[attrs['slot']]
                self.view_stride(binding.view, axis, result)
                result[-1] = replace(result[-1], result=ins.result)
                continue
            if 'input' in attrs:
                if ins.op == 'arm_gather' and not attrs.get('affine_view'):
                    raise NotImplementedError('batch gather requires an affine source base')
                if ins.op not in _INPUT_ADDRESS:
                    raise NotImplementedError('unmapped batch source address: ' + ins.op)
                binding = self.bindings[attrs['input']]
                leaf, _ = self.view(binding.view)
                position = self.binding_offset(binding, coordinates, result)
                address, bytes_ = _INPUT_ADDRESS[ins.op]
                if bytes_:
                    width = {'f32': 4, 'i32': 4, 'f16': 2, 'bf16': 2, 'i8': 1, 'u8': 1}[leaf.dtype.value]
                    position = self.binary(result, 'mul', position, self.const(result, width))
                args[address] = self.binary(result, 'add', args[address], position)
                attrs['input'] = self.inputs[leaf]
            if 'output' in attrs:
                if ins.op not in _OUTPUT_ADDRESS:
                    raise NotImplementedError('unmapped batch output address: ' + ins.op)
                address = _OUTPUT_ADDRESS[ins.op]
                args[address] = self.binary(result, 'add', args[address], self.output_offset(coordinates, result))
            if ins.op in ('arm_tile', 'arm_stream'):
                args.extend(v for v in coordinates if v is not None)
            result.append(replace(ins, args=tuple(args), attrs=attrs, body=self.rewrite(ins.body, coordinates)))
        return result


def _inline_streams(block):
    result = []
    for ins in block:
        if ins.op == 'arm_stream': result.extend(_inline_streams(ins.body))
        else: result.append(replace(ins, body=_inline_streams(ins.body)) if ins.body else ins)
    return result


def _fold_single_rows(kernel, schedule, target):
    """Fill idle matrix rows with independent products sharing a right operand."""
    if (not target.sme_bits or len(kernel.outputs) != 1
            or schedule.shared_packing or schedule.streaming_packing):
        return False
    output, = kernel.outputs
    while output.op in {'add', 'sub', 'mul', 'div'}:
        left, right = output.args
        if left.op == 'constant' and not left.shape:
            output = right
        elif right.op == 'constant' and not right.shape:
            output = left
        else:
            return False
    if output.op != 'batched_matmul' or output.dtype.value != 'f32':
        return False
    left, right = output.args
    if (left.dtype.value != 'f32' or right.dtype.value != 'f32' or len(left.shape) < 3
            or left.shape[-2] != 1 or not 1 < left.shape[-3] <= schedule.tile[0]
            or (len(right.shape) > 2 and right.shape[-3] != 1)
            or min(left.shape[-1], right.shape[-1]) < target.sme_bits // 32):
        return False
    return all(_input_view(n) or (n.op == 'cast' and _input_view(n.args[0])
               and n.args[0].dtype.value in {'bf16', 'f16'}) for n in (left, right))


def lower_sme_batch(kernel, schedule, target):
    from .arm import lower_sme
    kernel = common_subexpressions(kernel)
    fold_rows = _fold_single_rows(kernel, schedule, target)
    child, bindings = slice_graph(kernel, fold_rows=fold_rows)
    program = lower_sme(child, replace(schedule, output_layout='contiguous'), target)
    return wrap_batch(kernel, schedule, target, bindings, program, fold_rows=fold_rows)


def wrap_batch(kernel, schedule, target, bindings, program, *, fold_rows=False):
    """Bind matrix addresses and lifetimes without changing its numerical loops."""
    if schedule.streaming_packing:
        coalesce_preparation(program)
    l = BatchLowerer(kernel, Schedule(math_mode=schedule.math_mode))
    l.schedule = schedule
    l.lanes = target.sme_bits // 32 if target.sme_bits else 0
    l.bindings = bindings
    validate_preparations(program)
    l.child_strides = []
    for binding in l.bindings:
        l.child_strides.extend((binding, axis) for axis in range(len(binding.axes), len(binding.view.shape)))
    batch_shape = kernel.outputs[0].shape[:-2]
    if fold_rows:
        batch_shape = batch_shape[:-1]
    if not math.prod(kernel.outputs[0].shape):
        body = lower_output_views(l, [])
        return replace(program, kernel=kernel, schedule=schedule, body=body, setup=[], stride_count=l.stride_count,
                       workspace_bytes=0, preparations=(), allocations=(), workspace_references=(), workspace_plan=None)
    levels = [[] for _ in range(len(batch_shape)+1)]
    named = {node.attr('name'): binding for node, binding in zip(program.kernel.inputs, l.bindings)}
    for preparation in program.preparations:
        operands = Kernel('operand', preparation.operand).inputs
        dependencies = [axis for node in operands for axis in named[node.attr('name')].axes if axis is not None]
        depth = max(dependencies, default=-1) + 1
        levels[depth].append(preparation)
    setup, preparations, plan = [], [], []

    def at_depth(depth, coordinates):
        body = []
        for region in levels[depth]:
            packed = l.rewrite(program.setup[region.start:region.stop], coordinates)
            if depth == len(batch_shape) and schedule.streaming_packing:
                packed = _inline_streams(packed)
            start = len(setup) if depth == 0 else 0
            if depth == 0:
                setup.extend(packed)
                operand = named[Kernel('operand', region.operand).inputs[0].attr('name')].view
                preparations.append(PreparationRegion(operand, region.buffer, region.size, start, len(setup), region.layout))
            else:
                body.extend(packed)
            plan.append(dict(buffer=region.buffer, bytes=region.size, batch_depth=depth,
                             executions=math.prod(batch_shape[:depth])))
        if depth == len(batch_shape):
            compute = l.rewrite(program.body, coordinates)
            if ordinary_driver(program):
                body.extend(compute)
            else:
                if schedule.streaming_packing:
                    compute = body + compute
                    body = []
                body.append(Instruction('arm_stream', args=tuple(coordinates), body=compute))
            return body
        iv = l.value('i64')
        inner = at_depth(depth+1, coordinates[:depth] + (iv,) + coordinates[depth+1:])
        body.append(Instruction('for', attrs={'iv': iv, 'extent': batch_shape[depth]}, body=inner))
        return body

    body = lower_output_views(l, at_depth(0, (None,) * len(batch_shape)))
    workspace_plan = dict(program.workspace_plan or {})
    workspace_plan['batch_preparations'] = plan
    workspace_plan['batch_shape'] = list(batch_shape)
    if fold_rows:
        workspace_plan['batch_rows'] = kernel.outputs[0].shape[-3]
    return replace(program, kernel=kernel, schedule=schedule, setup=setup, body=body,
                   preparations=tuple(preparations), stride_count=l.stride_count, workspace_plan=workspace_plan)
