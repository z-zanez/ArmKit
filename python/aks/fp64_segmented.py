"""Cache-bounded, ordered-K consumers of shared segment-major FP64 operands."""
from dataclasses import replace

from .lowering import Instruction
from .packing_tiles import rectangular_tiles
from .sme_fp64 import FP64SMELowerer


def layout(shape, schedule, cache):
    if (not cache or cache <= 0 or min(shape) <= 0 or schedule.matrix_engine != 'sme'
            or schedule.packed_layout != 'panel-major' or schedule.reduction_unroll != 1
            or schedule.load_ahead or schedule.k_pipeline or schedule.streaming_packing):
        return None
    m, n, k = shape
    bm, bn, bk = schedule.tile
    if m < 4*bm or n < 4*bn or 8*k*n <= cache:
        return None
    mc, nc = 2*bm, 2*bn
    budget = cache*3//4
    if 8*(k*(mc+nc)+mc*nc) <= budget:
        return None
    capacity = (budget-8*mc*nc)//(8*(mc+nc))
    if capacity < 32:
        return None
    initial_k = 1 << (capacity.bit_length()-1)
    if initial_k >= k:
        return None

    def widths(unit, extent):
        width = 2*unit
        while width <= extent:
            yield width
            width *= 2

    choices = []
    for rows in widths(bm, m):
        for columns in widths(bn, n):
            capacity = (budget-8*rows*columns)//(8*(rows+columns))
            kc = min(k, capacity//bk*bk)
            if kc < bk or kc >= k:
                continue
            nr, nn, nk = (m+rows-1)//rows, (n+columns-1)//columns, (k+kc-1)//kc
            operand_bytes = 8*k*(m*nn+n*nr)
            partial_bytes = 16*m*n*(nk-1)
            choices.append((operand_bytes+partial_bytes, nk, nr*nn,
                            abs(rows-columns), rows, columns, kc))
    return tuple(min(choices)[-3:]) if choices else (mc, nc, initial_k)


def lower_shared_task(kernel, schedule, target, cache):
    if (schedule.direct_rhs or 'sme-fa64' not in target.features
            or len(kernel.outputs) != 1 or kernel.outputs[0].op != 'matmul'
            or kernel.outputs[0].dtype.value != 'f64'):
        return None
    dot = kernel.outputs[0]
    blocking = layout((*dot.shape, dot.args[0].shape[1]), schedule, cache)
    if blocking is None:
        return None
    return SegmentedLowerer(kernel, schedule, target, blocking).lower()


def select_shared_packing(kernel, schedule, target, cache):
    if not schedule.shared_packing or 'sme-fa64' not in target.features:
        return schedule
    from .partition import partition
    plan = partition(kernel, schedule)
    if any(layout((*task.kernel.outputs[0].shape, task.kernel.outputs[0].args[0].shape[1]),
                  schedule, cache) for task in plan.tasks):
        return replace(schedule, direct_rhs=False)
    return schedule


class SegmentedLowerer(FP64SMELowerer):
    def __init__(self, kernel, schedule, target, blocking):
        super().__init__(kernel, schedule, target)
        self.full_k, self.blocking = self.k, blocking
        self.packing_operand = None

    def view_offset(self, node, indices, body):
        if node is not self.packing_operand:
            return super().view_offset(node, indices, body)
        indices = list(indices)
        indices[1-self.packing_axis] = self.binary(body, 'add', indices[1-self.packing_axis], self.origin)
        self.packing_operand = None
        try:
            return super().view_offset(node, tuple(indices), body)
        finally:
            self.packing_operand = node

    def packed_offset(self, body, panel, kk, base):
        axis = 0 if base == 0 else 1
        panels = ((self.m, self.n)[axis]+self.lanes-1)//self.lanes
        start = self.binary(body, 'mul', self.origin, self.const(body, panels))
        relative = self.binary(body, 'add', self.binary(body, 'mul', panel,
                               self.const(body, self.k)), kk)
        words = self.binary(body, 'add', start, relative)
        address = self.workspace_base(body, base*8, unit=8)
        return self.binary(body, 'add', address,
                           self.binary(body, 'mul', words, self.const(body, self.lanes)))

    def pack(self, operand, axis, base):
        body = []
        width = self.blocking[2]
        previous_k, previous_origin = self.k, self.origin

        def segment(destination, size, origin):
            self.k, self.origin = size, origin
            self.packing_axis, self.packing_operand = axis, operand
            destination.extend(super(SegmentedLowerer, self).pack_vectors(operand, axis, base))
            self.packing_operand = None

        full, tail = divmod(self.full_k, width)
        if full:
            loop, iv = [], self.value('i64')
            origin = self.binary(loop, 'mul', iv, self.const(loop, width))
            segment(loop, width, origin)
            body.append(Instruction('for', attrs=dict(iv=iv, extent=full), body=loop))
        if tail:
            segment(body, tail, self.const(body, full*width))
        self.k, self.origin = previous_k, previous_origin
        return body

    def output_columns(self, columns, a_tiles, b_tiles, kk=None, widths=None):
        original = []
        super().output_columns(original, a_tiles, b_tiles, kk, widths)
        assert original[0].op == 'arm_za_zero'
        restore = []
        nc = len(b_tiles)
        for r, (start, active, _, _) in enumerate(a_tiles):
            count = active if widths is None else min(self.lanes, max(0, widths[0]-r*self.lanes))
            if type(count) is int and count == 0:
                continue
            rows, ri = [], self.value('i64')
            row = self.binary(rows, 'add', start, ri)
            for c, (col, _, predicate, _) in enumerate(b_tiles):
                if widths is not None and c*self.lanes >= widths[1]:
                    continue
                if self.schedule.output_layout == 'strided':
                    sr = self.emit(rows, 'stride', 'i64', slot=self.stride_count)
                    sc = self.emit(rows, 'stride', 'i64', slot=self.stride_count+1)
                else:
                    sr, sc = self.const(rows, self.n), self.const(rows, 1)
                valid = self.binary(rows, 'lt', col, self.const(rows, self.n), 'bool')
                safe = self.emit(rows, 'select', 'i64', valid, col, self.const(rows, 0))
                offset = self.binary(rows, 'add', self.binary(rows, 'mul', row, sr),
                                     self.binary(rows, 'mul', safe, sc))
                direct = Instruction('arm_f64_za_restore_output', args=(predicate, ri, offset, sc),
                                     attrs=dict(tile=r*nc+c, output=0, contiguous=True))
                if self.schedule.output_layout == 'contiguous':
                    rows.append(direct)
                else:
                    unit = self.binary(rows, 'eq', sc, self.const(rows, 1), 'bool')
                    other = self.emit(rows, 'logical_not', 'bool', unit)
                    rows.append(Instruction('if', args=(unit,), body=[direct]))
                    rows.append(Instruction('if', args=(other,), body=[
                        replace(direct, attrs=dict(direct.attrs, contiguous=False))]))
            restore.append(Instruction('for', attrs=dict(iv=ri, extent=count, unroll=False), body=rows))
        continued = self.binary(columns, 'gt', self.origin, self.const(columns, 0), 'bool')
        columns.append(original[0])
        columns.append(Instruction('if', args=(continued,), body=restore))
        columns.extend(original[1:])

    def output_body(self):
        mc, nc, kc = self.blocking
        bm, bn, _ = self.schedule.tile
        nr, nv = bm//self.lanes, bn//self.lanes
        result = []

        def macro(body, starts, sizes):
            def phase(destination, width, origin):
                self.k, self.origin = width, origin

                def micro(dst, positions, extents):
                    aa = self.static_axis(dst, positions[0], extents[0], nr)
                    bb = self.static_axis(dst, positions[1], extents[1], nv)
                    self.output_columns(dst, aa, bb, widths=extents)

                rectangular_tiles(self, (sizes[0], sizes[1]), (bm, bn), (0, 1),
                                  destination, micro, (starts[0], starts[1]))
            full, tail = divmod(self.full_k, kc)
            if full:
                block, iv = [], self.value('i64')
                origin = self.binary(block, 'mul', iv, self.const(block, kc))
                phase(block, kc, origin)
                body.append(Instruction('for', attrs=dict(iv=iv, extent=full), body=block))
            if tail:
                phase(body, tail, self.const(body, full*kc))

        rectangular_tiles(self, (self.m, self.n), (mc, nc), (0, 1), result, macro)
        self.k = self.full_k
        return result

    def lower(self):
        program = super().lower()
        program.preparations = tuple(replace(region, layout=tuple(sorted(dict(
            region.layout, order='segment-panel-k-lane', segment_k=self.blocking[2]).items())))
            for region in program.preparations)
        return program
