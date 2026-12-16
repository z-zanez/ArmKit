"""Row-vectorized single-column FP32 products with ordered K accumulation."""

from .arm import ArmFP32Lowerer, ArmVectorLowerer
from .lowering import Instruction


class SVEMatvecLowerer(ArmFP32Lowerer):
    def epilogue(self, node, row, col, predicate, accumulator, body, cache, *, vector_axis=0):
        # Unlike the guarded SME column path, a fused bias can be strided.
        if (node.op in {'input', 'transpose', 'index'} and len(node.shape) == 2
                and node.shape[0] > 1):
            if node not in cache:
                cache[node] = self.load_view(node, (row, col), 0, predicate, body)
            return cache[node]
        return super().epilogue(node, row, col, predicate, accumulator, body, cache,
                                vector_axis=vector_axis)

    def lower(self):
        m, n = self.dot.shape
        if n != 1:
            raise ValueError('row-vectorized matvec requires a single output column')
        if not m:
            return self.make_program([], workspace_bytes=0)
        return self.make_program(*self.ordered_body())

    def ordered_body(self, *, output_axis=0, row_view=None):
        """Build raw ordered loops before shared workspace/output lowering."""
        m, _ = self.dot.shape
        k = self.dot.args[0].shape[1]
        vectors = min(self.schedule.tile[0] * (self.schedule.tile[1] // self.lanes),
                      (m + self.lanes - 1) // self.lanes)
        rows, reduction = [], []
        group, kk = self.value('i64'), self.value('i64')
        axes = () if row_view is None else tuple((self.value('i64'), n) for n in row_view.shape[1:])
        if axes:
            # Advance the original axes in K order. Only the vector operand
            # uses a flat index, so no divide or remainder is needed.
            kk = self.const(reduction, 0)
            for iv, extent in axes:
                kk = self.binary(reduction, 'add', self.binary(
                    reduction, 'mul', kk, self.const(reduction, extent)), iv)
        start = self.binary(rows, 'mul', group, self.const(rows, vectors * self.lanes))
        zero = self.const(rows, 0)
        full = self.emit(reduction, 'arm_full_predicate', 'vpred')
        rhs = self.dot.args[1]
        if axes and rhs.op == 'reshape':
            # The scalar consumer and the reshaped source traverse the same
            # non-unit axes. Forward their coordinates without unflattening K.
            active = iter(iv for iv, extent in axes if extent != 1)
            src = rhs.args[0]
            coords = tuple(zero if extent == 1 else next(active) for extent in src.shape)
            scalar = self.expression(src, coords, reduction, {})
            x = self.emit(reduction, 'arm_splat', 'vf32', scalar)
        else:
            x = self.load_view(rhs, (kk, zero), -1, full, reduction)
        accumulators, updates, results, locations = [], [], [], []
        for index in range(vectors):
            row = self.binary(rows, 'add', start, self.const(rows, index * self.lanes))
            valid = self.binary(rows, 'lt', row, self.const(rows, m), 'bool')
            safe = self.emit(rows, 'select', 'i64', valid, row, zero)
            remaining = self.binary(rows, 'sub', self.const(rows, m), row)
            predicate = self.emit(rows, 'arm_predicate', 'vpred', remaining)
            if axes:
                a = self.load_view(row_view, (safe, *(iv for iv, _ in axes)),
                                   0, predicate, reduction)
            else:
                a = self.load_view(self.dot.args[0], (safe, kk), 0, predicate, reduction)
            accumulator, result = self.value('vf32'), self.value('vf32')
            updates.append(self.emit(reduction, 'arm_fma', 'vf32', predicate, accumulator, a, x))
            accumulators.append(accumulator)
            results.append(result)
            locations.append((safe, predicate, result))
        chain = axes or ((kk, k),)
        for depth in reversed(range(len(chain))):
            iv, extent = chain[depth]
            partials = tuple(self.value('vf32') for _ in results) if depth else tuple(results)
            attrs = dict(iv=iv, extent=extent, accs=tuple(accumulators), results=partials)
            if depth:
                accumulators = tuple(self.value('vf32') for _ in accumulators)
                attrs['initials'] = accumulators
            reduction = [Instruction('reduce_group', args=tuple(updates), attrs=attrs, body=reduction)]
            updates = partials
        rows.extend(reduction)
        for row, predicate, result in locations:
            value = self.epilogue(self.output, row, zero, predicate, result, rows, {})
            rows.append(Instruction('arm_store', args=(predicate, row, value),
                                    attrs={'output': 0, 'vector_axis': output_axis}))
        body = [Instruction('for', attrs={'iv': group,
            'extent': (m + vectors*self.lanes - 1) // (vectors*self.lanes)}, body=rows)]
        return self.prologue + body, self.packing()


def _single_read_view(left, right, capacity):
    """Forward view coordinates only when every scalar serves all output rows."""
    if left.shape[0] > capacity or right.op != 'reshape':
        return False
    from .sve_reduction import unit_reshape_axes
    node = right.args[0]
    if unit_reshape_axes(left.args[0].shape[1:], node.shape) is None:
        return False
    while node.op in ('transpose', 'window', 'reshape'):
        node = node.args[0]
    return node.op == 'input'


def permuted_column(kernel, capacity=0):
    """A collapsed K with the output rows still on the original fast axis."""
    from .sme_operand_fusion import permuted_rows
    from .sme_column_output import transposed_product
    from .partition import _input_view
    if len(kernel.outputs) != 1:
        return None
    out = kernel.outputs[0]
    if out.op not in ('matmul', 'transpose') or not kernel.is_concrete:
        return None
    dot = out if out.op == 'matmul' else transposed_product(out)
    if dot is None or len(dot.shape) != 2 or dot.shape[1] != 1 or dot.dtype.value != 'f32':
        return None
    a, b = dot.args
    if (permuted_rows(a) and b.dtype.value == 'f32'
            and (_input_view(b) or _single_read_view(a, b, capacity))):
        return dot


def permuted_schedule(kernel, target, layout='contiguous'):
    from .schedule import Schedule
    if target.sve_bits and 'sve' in target.features:
        lanes = target.sve_bits // 32
        if permuted_column(kernel, 4*lanes) is not None:
            return Schedule(matrix_engine='sve', tile=(1, 4*lanes, 1), output_layout=layout)


class PermutedColumnLowerer(SVEMatvecLowerer):
    """Consume a permuted row view without staging a single-use matrix."""
    def __init__(self, kernel, schedule, target):
        ArmVectorLowerer.__init__(self, kernel, schedule, target.sve_bits // 32)
        self.output = self.dot = permuted_column(self.kernel, schedule.tile[1])

    def load_view(self, node, indices, varying_axis, predicate, body):
        from .sme_operand_fusion import OperandExpression
        return OperandExpression.load_view(self, node, indices, varying_axis, predicate, body)

    def lower(self):
        out = self.kernel.outputs[0]
        axis = 0 if out is self.dot else len(out.shape)-1
        return self.make_program(*self.ordered_body(output_axis=axis, row_view=self.dot.args[0].args[0]))
