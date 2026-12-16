"""Register-tiled FP64 products with ordered strict or fused arithmetic."""
from dataclasses import replace

from .arm import ArmViewLowerer
from .lowering import Instruction
from .schedule import Schedule
from .transforms import common_subexpressions


class FP64Lowerer(ArmViewLowerer):
    def __init__(self, kernel, schedule, target):
        target.require('sve')
        if not target.sve_bits:
            raise ValueError('FP64 SVE requires a verified vector length')
        self.lanes = target.sve_bits // 64
        bm, bn, bk = schedule.tile
        if (bm not in (1, 2, 4, 8) or bn % self.lanes or not 1 <= bn//self.lanes <= 4
                or bm * (bn//self.lanes) > 16 or bk != 1):
            raise ValueError('FP64 SVE tile requires 1-16 accumulator vectors and K step one')
        if schedule != Schedule(matrix_engine='sve', tile=schedule.tile,
                                output_layout=schedule.output_layout, math_mode=schedule.math_mode):
            raise NotImplementedError('FP64 SVE supports masked serial matrix scheduling')
        if (len(kernel.outputs) != 1 or kernel.outputs[0].op != 'matmul'
                or any(n.dtype.value != 'f64' or n.op not in {'input', 'index', 'transpose', 'matmul'}
                       for n in kernel.nodes)
                or sum(n.op == 'matmul' for n in kernel.nodes) != 1):
            raise NotImplementedError('FP64 SVE requires one plain product of input views')
        super().__init__(common_subexpressions(kernel), Schedule())
        self.schedule, self.target = schedule, target
        self.dot = self.kernel.outputs[0]
        for operand in self.dot.args:
            self.view(operand)

    def multiply_add(self, body, predicate, acc, lhs, rhs):
        term = self.emit(body, 'arm_f64_mul', 'vf64', predicate, lhs, rhs)
        result = self.emit(body, 'arm_f64_add', 'vf64', predicate, acc, term)
        if self.schedule.math_mode == 'fast':
            # Contract only this adjacent pair; preserve SSA IDs and K order.
            body[-2:] = [replace(body[-1], op='arm_f64_fma', args=(predicate, acc, lhs, rhs))]
        return result

    def column_vector(self, columns, start, offset):
        n, bn = self.dot.shape[1], self.schedule.tile[1]
        col = self.binary(columns, 'add', start, self.const(columns, offset))
        # The last column tile has the fewest valid lanes at this offset.
        if n - ((n-1)//bn)*bn - offset >= self.lanes:
            return col, self.emit(columns, 'arm_f64_all_true', 'vpred64')
        remaining = self.binary(columns, 'sub', self.const(columns, n), col)
        predicate = self.emit(columns, 'arm_f64_predicate', 'vpred64', remaining)
        valid = self.binary(columns, 'lt', col, self.const(columns, n), 'bool')
        safe = self.emit(columns, 'select', 'i64', valid, col, self.const(columns, 0))
        return safe, predicate

    def tiled(self, contiguous):
        a, b = self.dot.args
        m, n = self.dot.shape
        bm, bn, _ = self.schedule.tile
        body = []
        if not m or not n:
            return body

        def tile(parent, first_row, height):
            columns, reduction = [], []
            group, kk = self.value('i64'), self.value('i64')
            start = self.binary(columns, 'mul', group, self.const(columns, bn))
            stride = self.view_stride(b, 1, columns)
            leaf, _ = self.view(b)
            pieces = []
            for offset in range(0, min(bn, n), self.lanes):
                safe, predicate = self.column_vector(columns, start, offset)
                address = self.view_offset(b, (kk, safe), reduction)
                rhs = self.emit(reduction, 'arm_f64_load', 'vf64', predicate, address, stride,
                                input=self.inputs[leaf], contiguous=contiguous)
                pieces.append((safe, predicate, rhs))
            accs, updates, results, stores = [], [], [], []
            for r in range(height):
                row = self.binary(columns, 'add', first_row, self.const(columns, r))
                scalar = self.expression(a, (row, kk), reduction, {})
                lhs = self.emit(reduction, 'arm_f64_splat', 'vf64', scalar)
                for col, predicate, rhs in pieces:
                    acc, result = self.value('vf64'), self.value('vf64')
                    updates.append(self.multiply_add(reduction, predicate, acc, lhs, rhs))
                    accs.append(acc)
                    results.append(result)
                    stores.append((row, col, predicate, result))
            columns.append(Instruction('reduce_group', args=tuple(updates), attrs=dict(
                iv=kk, extent=a.shape[1], accs=tuple(accs), results=tuple(results)), body=reduction))
            for row, col, predicate, result in stores:
                if self.schedule.output_layout == 'strided':
                    # make_program appends the output descriptor slots to the ABI.
                    sr = self.emit(columns, 'stride', 'i64', slot=self.stride_count)
                    sc = self.emit(columns, 'stride', 'i64', slot=self.stride_count+1)
                else:
                    sr, sc = self.const(columns, n), self.const(columns, 1)
                position = self.binary(columns, 'add', self.binary(columns, 'mul', row, sr),
                                       self.binary(columns, 'mul', col, sc))
                columns.append(Instruction('arm_f64_store', args=(predicate, position, sc, result),
                    attrs=dict(output=0, contiguous=self.schedule.output_layout == 'contiguous')))
            parent.append(Instruction('for', attrs=dict(iv=group, extent=(n+bn-1)//bn), body=columns))

        if m // bm:
            rows, group = [], self.value('i64')
            tile(rows, self.binary(rows, 'mul', group, self.const(rows, bm)), bm)
            body.append(Instruction('for', attrs=dict(iv=group, extent=m//bm), body=rows))
        if m % bm:
            tile(body, self.const(body, m//bm*bm), m % bm)
        return body

    def lower(self):
        from .sve_fp64_singleton import SingletonLowerer, eligible

        if eligible(self):
            return SingletonLowerer(self.kernel, self.schedule, self.target).lower()
        guard = []
        stride = self.view_stride(self.dot.args[1], 1, guard)
        unit = self.binary(guard, 'eq', stride, self.const(guard, 1), 'bool')
        other = self.emit(guard, 'logical_not', 'bool', unit)
        body = guard + [Instruction('if', args=(unit,), body=self.tiled(True)),
                        Instruction('if', args=(other,), body=self.tiled(False))]
        return replace(self.make_program(body, workspace_bytes=0), sve_bits=self.target.sve_bits)
