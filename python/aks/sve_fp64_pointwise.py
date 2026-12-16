"""Masked FP64 affine-view expressions, retaining their arithmetic tree."""
from dataclasses import replace
import math
from .arm import ArmViewLowerer
from .lowering import Instruction
from .schedule import Schedule
from .sve_pow import binary_exponent
from .sve_fp64_sum import byte_records, shared_body, shared_sums
from .transforms import common_subexpressions

_OPERATIONS = frozenset({'input', 'index', 'transpose', 'constant', 'add', 'sub',
                         'mul', 'div', 'sqrt', 'abs', 'fma'})
_VIEWS = {'input', 'index', 'transpose'}
_INTEGERS = {'i8', 'u8', 'i32'}


def _supported(node):
    if node.op in {'index', 'transpose'} and node.args[0].op not in _VIEWS:
        return False
    if node.dtype.value in _INTEGERS:
        return node.op in _VIEWS or node.op == 'constant' and not node.shape
    if node.dtype.value != 'f64':
        return False
    if node.op == 'cast':
        return node.args[0].dtype.value in _INTEGERS
    if node.op == 'pow':
        return binary_exponent(node) is not None
    return node.op in _OPERATIONS


def eligible(kernel):
    kernel = common_subexpressions(kernel)
    return _eligible(kernel)


def _eligible(kernel):
    if shared_sums(kernel, _supported):
        return True
    reduction = kernel.outputs[0] if len(kernel.outputs) == 1 and kernel.outputs[0].op == 'sum' else None
    if reduction is not None and reduction.attr('axis') != len(reduction.args[0].shape) - 1:
        return False
    return (bool(kernel.outputs) and all(output.dtype.value == 'f64' and
            (output.shape or output is reduction) for output in kernel.outputs)
        and all(type(size) is int for node in kernel.nodes for size in node.shape)
        and all(node is reduction or _supported(node) for node in kernel.nodes))


class FP64PointwiseLowerer(ArmViewLowerer):
    def __init__(self, kernel, schedule, target):
        kernel = common_subexpressions(kernel)
        target.require('sve')
        if not target.sve_bits:
            raise NotImplementedError('requires known SVE length')
        if not _eligible(kernel):
            raise NotImplementedError('unsupported pointwise expression')
        super().__init__(common_subexpressions(kernel), Schedule())
        self.schedule, self.target = schedule, target
        self.lanes = target.sve_bits // 64
        self.output_stride_slots = []
        slot = self.stride_count
        for output in self.kernel.outputs:
            self.output_stride_slots.append(slot)
            slot += len(output.shape)
        expected = Schedule(matrix_engine='sve',tile=schedule.tile,
                            output_layout=schedule.output_layout,math_mode=schedule.math_mode)
        if (schedule != expected or schedule.tile[0] != 1 or schedule.tile[2] != 1
                or schedule.tile[1] not in range(self.lanes,9*self.lanes,self.lanes)):
            raise NotImplementedError('pointwise vectorization requires a serial vector schedule')
        self.prologue, self.scalars = [], {}
        from .access_analysis import AccessAnalysis
        self._access_analysis = AccessAnalysis()
        self.strided_views = set()
        self.paired_words = set()
        for n in self.kernel.nodes:
            if n.op in {'input', 'index', 'transpose'}:
                self.view(n)
                if n.shape and n.shape[-1] > 1 and self._access_analysis.view(n).axes[-1].multiple != 1:
                    self.strided_views.add(n)
                    # The fast path checks the input's unit stride. Read two
                    # adjacent words only when the slice owns a full pair,
                    # including the high word of its final active lane.
                    if (n.op == 'index' and n.args[0].op == 'input' and n.dtype.value == 'i32'
                            and target.triple.startswith('aarch64-')):
                        from .indexing import index_map
                        src = n.args[0]
                        axis, start, step = index_map(src.shape, n.attr('index'))[-1]
                        if (axis == len(n.shape)-1 and step == 2
                                and start + 2 * n.shape[-1] <= src.shape[-1]):
                            self.paired_words.add(n)

    def vector(self, node, indices, predicate, body, cache, contiguous):
        if node in cache:
            return cache[node]
        if not node.shape:
            if node not in self.scalars:
                scalar = self.expression(node, (), self.prologue, {})
                self.scalars[node] = self.emit(self.prologue, 'arm_f64_splat', 'vf64', scalar)
            return self.scalars[node]
        if node.op in {'input', 'index', 'transpose'}:
            indices = indices[-len(node.shape):]
            coords = tuple(self.const(body, 0) if size == 1 else index
                           for size, index in zip(node.shape, indices))
            address = self.view_offset(node, coords, body)
            leaf, _ = self.view(node)
            stride = self.view_stride(node, len(node.shape)-1, body)
            if node.shape[-1] == 1:
                stride = self.const(body, 0)
            attrs = dict(input=self.inputs[leaf], contiguous=contiguous and node.shape[-1] != 1
                         and node not in self.strided_views)
            if node.dtype.value in _INTEGERS:
                if contiguous and node in self.paired_words:
                    attrs['paired_words'] = True
                value = self.emit(body, 'arm_f64_integer_load', 'vi64', predicate, address, stride,
                                  storage=node.dtype.value, **attrs)
            else:
                value = self.emit(body, 'arm_f64_load', 'vf64', predicate, address, stride, **attrs)
        elif node.op == 'pow':
            # Preserve the rounding boundary of 2**e, including overflow and
            # subnormals, before any consumer multiplies by another value.
            exponent = self.vector(node.args[1].args[0], indices, predicate, body, cache, contiguous)
            value = self.emit(body, 'arm_f64_pow2i', 'vf64', predicate, exponent)
        elif node.op == 'cast':
            operand = self.vector(node.args[0], indices, predicate, body, cache, contiguous)
            value = self.emit(body, 'arm_f64_from_integer', 'vf64', predicate, operand)
        elif node.op == 'constant':
            value = self.emit(body, 'arm_f64_splat', 'vf64', self.const(body, node.attr('value'), 'f64'))
        else:
            args = [self.vector(n, indices, predicate, body, cache, contiguous) for n in node.args]
            if node.op == 'fma':
                args = [args[2], args[0], args[1]]
            value = self.emit(body, 'arm_f64_' + node.op, 'vf64', predicate, *args)
        cache[node] = value
        return value

    def loops(self, contiguous, outputs):
        if len(outputs) == 1 and outputs[0][1].op == 'sum':
            from .sve_fp64_sum import terminal_sum
            return terminal_sum(self, outputs[0][1], contiguous)
        if contiguous and not self.strided_views:
            from .fp64_neighborhood import lower_neighborhood
            loops = lower_neighborhood(self, outputs)
            if loops is not None:
                return loops
        shape = outputs[0][1].shape
        if not shape or not math.prod(shape):
            return []
        width = min(8, max(1, self.schedule.tile[1] // self.lanes))
        width = min(width, (shape[-1] + self.lanes - 1) // self.lanes)
        body, row = [], self.value('i64')
        outer_shape = shape[:-1]
        coords, remaining = [], row
        for size in reversed(outer_shape):
            coords.insert(0, self.binary(body, 'rem', remaining, self.const(body, size)))
            remaining = self.binary(body, 'idiv', remaining, self.const(body, size))
        columns, group = [], self.value('i64')
        start = self.binary(columns, 'mul', group, self.const(columns, self.lanes*width))
        for offset in range(0, self.lanes*width, self.lanes):
            part = []
            col = self.binary(columns, 'add', start, self.const(columns, offset))
            count = self.binary(part, 'sub', self.const(part, shape[-1]), col)
            predicate = self.emit(part, 'arm_f64_predicate', 'vpred64', count)
            indices = (*coords, col)
            cache = {}
            for output_id, output in outputs:
                value = self.vector(output, indices, predicate, part, cache, contiguous)
                if self.schedule.output_layout == 'strided':
                    address = self.const(part, 0)
                    for axis, index in enumerate(indices):
                        stride = self.emit(part, 'stride', 'i64', slot=self.output_stride_slots[output_id]+axis)
                        address = self.binary(part, 'add', address, self.binary(part, 'mul', index, stride))
                else:
                    address = self.binary(part, 'add', self.binary(part, 'mul', row, self.const(part, shape[-1])), col)
                    stride = self.const(part, 1)
                part.append(Instruction('arm_f64_store', args=(predicate, address, stride, value),
                            attrs=dict(output=output_id, contiguous=contiguous)))
            valid = self.binary(columns, 'lt', col, self.const(columns, shape[-1]), 'bool')
            columns.append(Instruction('if', args=(valid,), body=part))
        body.append(Instruction('for', attrs=dict(iv=group, extent=(shape[-1]+self.lanes*width-1)//(self.lanes*width)), body=columns))
        return [Instruction('for', attrs=dict(iv=row, extent=math.prod(outer_shape)), body=body)]

    def lower(self):
        sums = shared_sums(self.kernel, _supported)
        if sums:
            return self.lower_shared(sums)
        guard = []
        condition = self.const(guard, True, 'bool')
        for node in self.kernel.nodes:
            if (node.op in _VIEWS and node not in self.strided_views
                    and node.shape and node.shape[-1] != 1):
                stride = self.view_stride(node, len(node.shape)-1, guard)
                direct = self.binary(guard, 'eq', stride, self.const(guard, 1), 'bool')
                condition = self.binary(guard, 'and', condition, direct, 'bool')
        if self.schedule.output_layout == 'strided':
            for slot, output in zip(self.output_stride_slots, self.kernel.outputs):
                if output.op == 'sum':
                    continue
                stride = self.emit(guard, 'stride', 'i64', slot=slot+len(output.shape)-1)
                direct = self.binary(guard, 'eq', stride, self.const(guard, 1), 'bool')
                condition = self.binary(guard, 'and', condition, direct, 'bool')
        opposite = self.emit(guard, 'logical_not', 'bool', condition)
        from .output_fusion import root_output_groups as output_groups
        groups = output_groups(self.kernel.outputs, {})
        outputs = self.kernel.outputs
        if (1 < len(outputs) <= 4 and len(outputs[0].shape) == 1
                and 0 < outputs[0].shape[0] <= self.lanes
                and all(out.shape == outputs[0].shape for out in outputs)):
            groups = (tuple(enumerate(outputs)),)
        fast = [ins for group in groups for ins in self.loops(True, group)]
        fallback = [ins for group in groups for ins in self.loops(False, group)]
        return replace(self.make_program(self.prologue+guard+[
            Instruction('if', args=(condition,), body=fast),
            Instruction('if', args=(opposite,), body=fallback)]), sve_bits=self.target.sve_bits)

    def lower_shared(self, sums):
        # Shared sums use their own guards, which may skip sliced inputs.
        self.paired_words.clear()
        body = []
        direct = None
        checked = set()
        records = byte_records(self, sums[0].args[0].shape[0])
        for leaf, _ in records:
            stride = self.view_stride(leaf, 0, body)
            unit = self.binary(body, 'eq', stride, self.const(body, 1), 'bool')
            direct = unit if direct is None else self.binary(body, 'and', direct, unit, 'bool')
            checked.add(leaf)
        for node in self.kernel.nodes:
            if node.op in _VIEWS:
                continue
            for view in node.args:
                if (view.op not in _VIEWS or view in checked or view in self.strided_views
                        or not view.shape or view.shape[-1] <= 1):
                    continue
                checked.add(view)
                stride = self.view_stride(view, len(view.shape)-1, body)
                unit = self.binary(body, 'eq', stride, self.const(body, 1), 'bool')
                direct = unit if direct is None else self.binary(body, 'and', direct, unit, 'bool')
        fallback, values = shared_body(self, sums, False)
        from . import radix_reduction
        terms = radix_reduction.plan(self, sums, records)
        if terms is not None:
            fast = radix_reduction.lower(self, terms, sums[0].args[0].shape[0])
            self.region_values.update(zip(sums, values))
            out, = self.kernel.outputs
            iv, loop = self.value('i64'), []
            value = self.expression(out, (iv,), loop, {})
            loop.append(Instruction('store', args=(iv, value), attrs={'output': 0}))
            fallback.append(Instruction('for', attrs=dict(iv=iv, extent=out.shape[0]), body=loop))
            body.append(Instruction('if_values', args=(direct,), attrs=dict(results=(), then_count=len(fast)),
                                    body=fast+fallback))
            return replace(self.make_program(self.prologue + body), sve_bits=self.target.sve_bits)
        if direct is None:
            body.extend(fallback)
        else:
            fast, fast_values = shared_body(self, sums, True, records)
            results = tuple(self.value('f64') for _ in sums)
            body.append(Instruction('if_values', args=(direct, *fast_values, *values),
                                    attrs=dict(results=results, then_count=len(fast)), body=fast + fallback))
            values = results
        self.region_values.update(zip(sums, values))
        for i, out in enumerate(self.kernel.outputs):
            iv, loop = self.value('i64'), []
            value = self.expression(out, self.unravel(out.shape, iv, loop), loop, {})
            loop.append(Instruction('store', args=(iv, value), attrs={'output': i}))
            body.append(Instruction('for', attrs=dict(iv=iv, extent=math.prod(out.shape)), body=loop))
        return replace(self.make_program(self.prologue + body), sve_bits=self.target.sve_bits)
