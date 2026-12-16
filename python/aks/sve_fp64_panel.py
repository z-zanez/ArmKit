"""Reuse a bounded contiguous RHS panel across ordered FP64 output row tiles."""
from dataclasses import replace

from .lowering import Instruction
from .sve_fp64 import FP64Lowerer


class PanelLowerer(FP64Lowerer):
    def eligible(self):
        m, n = self.dot.shape
        k = self.dot.args[0].shape[1]
        bm, bn, _ = self.schedule.tile
        return bool(m >= 2*bm and n >= bn and k and k*n*8 >= 65536)

    def tiled(self, contiguous):
        a, b = self.dot.args
        m, n = self.dot.shape
        k = a.shape[1]
        bm, bn, _ = self.schedule.tile
        body, columns = [], []
        group = self.value('i64')
        start = self.binary(columns, 'mul', group, self.const(columns, bn))
        stride = self.view_stride(b, 1, columns)
        leaf, _ = self.view(b)
        pieces = []
        pack, kk = [], self.value('i64')
        for offset in range(0, bn, self.lanes):
            safe, predicate = self.column_vector(columns, start, offset)
            address = self.view_offset(b, (kk, safe), pack)
            rhs = self.emit(pack, 'arm_f64_load', 'vf64', predicate, address, stride,
                            input=self.inputs[leaf], contiguous=contiguous)
            position = self.binary(pack, 'add', self.binary(pack, 'mul', kk, self.const(pack, bn)),
                                   self.const(pack, offset))
            pack.append(Instruction('arm_f64_panel_store', args=(predicate, position, rhs)))
            pieces.append((safe, predicate, offset))
        columns.append(Instruction('for', attrs=dict(iv=kk, extent=k), body=pack))

        def tile(parent, first_row, height):
            reduction, kk = [], self.value('i64')
            rhs_vectors = []
            for col, predicate, offset in pieces:
                position = self.binary(reduction, 'add',
                    self.binary(reduction, 'mul', kk, self.const(reduction, bn)), self.const(reduction, offset))
                rhs_vectors.append(self.emit(reduction, 'arm_f64_panel_load', 'vf64', predicate, position))
            accs, updates, results, stores = [], [], [], []
            for r in range(height):
                row = self.binary(parent, 'add', first_row, self.const(parent, r))
                scalar = self.expression(a, (row, kk), reduction, {})
                lhs = self.emit(reduction, 'arm_f64_splat', 'vf64', scalar)
                for (col, predicate, _), rhs in zip(pieces, rhs_vectors):
                    acc, result = self.value('vf64'), self.value('vf64')
                    updates.append(self.multiply_add(reduction, predicate, acc, lhs, rhs))
                    accs.append(acc)
                    results.append(result)
                    stores.append((row, col, predicate, result))
            parent.append(Instruction('reduce_group', args=tuple(updates), attrs=dict(
                iv=kk, extent=k, accs=tuple(accs), results=tuple(results)), body=reduction))
            for row, col, predicate, result in stores:
                if self.schedule.output_layout == 'strided':
                    sr = self.emit(parent, 'stride', 'i64', slot=self.stride_count)
                    sc = self.emit(parent, 'stride', 'i64', slot=self.stride_count+1)
                else:
                    sr, sc = self.const(parent, n), self.const(parent, 1)
                position = self.binary(parent, 'add', self.binary(parent, 'mul', row, sr),
                                       self.binary(parent, 'mul', col, sc))
                parent.append(Instruction('arm_f64_store', args=(predicate, position, sc, result),
                    attrs=dict(output=0, contiguous=self.schedule.output_layout == 'contiguous')))

        if m // bm:
            rows, group_row = [], self.value('i64')
            tile(rows, self.binary(rows, 'mul', group_row, self.const(rows, bm)), bm)
            columns.append(Instruction('for', attrs=dict(iv=group_row, extent=m//bm), body=rows))
        if m % bm:
            tile(columns, self.const(columns, m//bm*bm), m % bm)
        body.append(Instruction('for', attrs=dict(iv=group, extent=(n+bn-1)//bn), body=columns))
        return body

    def lower(self):
        if not self.eligible():
            # Preserve the entire original implementation, including value IDs.
            return FP64Lowerer(self.kernel, self.schedule, self.target).lower()
        size = self.dot.args[0].shape[1] * self.schedule.tile[1] * 8
        self.reserve_workspace(size, pinned=True)
        guard = []
        stride = self.view_stride(self.dot.args[1], 1, guard)
        unit = self.binary(guard, 'eq', stride, self.const(guard, 1), 'bool')
        other = self.emit(guard, 'logical_not', 'bool', unit)
        body = guard + [Instruction('if', args=(unit,), body=self.tiled(True)),
                        Instruction('if', args=(other,), body=self.tiled(False))]
        return replace(self.make_program(body), sve_bits=self.target.sve_bits)
