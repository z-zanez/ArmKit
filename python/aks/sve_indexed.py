"""SVE indexed extrema with first-index ties and first-NaN propagation."""

import math

from .lowering import Instruction


class SVEIndexedMixin:
    def indexed_horizontal(self, node):
        count = math.prod(node.shape)
        if not count: return []
        source, axis = node.args[0], node.attr('axis')
        length = source.shape[axis]
        floating = source.dtype.floating
        scalar, vector = ('f32', 'vf32') if floating else ('i32', 'vi32')
        prefix = 'arm_' if floating else 'arm_integer_'
        splat = 'arm_splat' if floating else 'arm_splat_i32'
        outer, inner = [], []
        output, chunk = self.value('i64'), self.value('i64')
        acc, best = self.value(scalar), self.value('i32')
        indices = list(self.unravel(node.shape, output, outer))
        start = self.binary(inner, 'mul', chunk, self.const(inner, self.lanes))
        pg = self.emit(inner, 'arm_predicate', 'vpred',
                       self.binary(inner, 'sub', self.const(inner, length), start))
        if node.attr('keepdims'): indices[axis] = start
        else: indices.insert(axis, start)
        value = self.vector_expression(source, tuple(indices), axis, pg, inner, {})
        operation = 'max' if node.op == 'argmax' else 'min'
        part = self.emit(inner, 'arm_horizontal_' + operation + ('' if floating else '_i32'),
                         scalar, pg, value)
        equal = self.emit(inner, prefix + 'eq', 'vpred', pg, value,
                          self.emit(inner, splat, vector, part))
        if floating:
            nan = self.emit(inner, 'arm_logical_not', 'vpred', pg,
                            self.emit(inner, 'arm_eq', 'vpred', pg, value, value))
            equal = self.emit(inner, 'arm_logical_or', 'vpred', pg, equal, nan)
        # Inactive lanes must never win, including integer identities and zeros.
        equal = self.emit(inner, 'arm_logical_and', 'vpred', pg, pg, equal)
        positions = self.emit(inner, 'arm_index_i32', 'vi32',
                              self.cast(inner, start, 'i32'), self.const(inner, 1, 'i32'))
        sentinel = self.emit(inner, 'arm_splat_i32', 'vi32', self.const(inner, 2147483647, 'i32'))
        positions = self.emit(inner, 'arm_integer_select', 'vi32', pg, equal, positions, sentinel)
        index = self.emit(inner, 'arm_horizontal_min_i32', 'i32', pg, positions)
        choose = self.indexed_choose(node, acc, best, part, inner)
        updates = (self.emit(inner, 'select', scalar, choose, part, acc),
                   self.emit(inner, 'select', 'i32', choose, index, best))
        result = self.value('i32')
        outer.append(Instruction('reduce_group', args=updates, attrs={
            'iv': chunk, 'extent': (length + self.lanes - 1) // self.lanes,
            'accs': (acc, best), 'results': (self.value(scalar), result),
            'initials': (0, -1)}, body=inner))
        self.materialized_store(node, self.unravel(node.shape, output, outer), result, outer)
        return [Instruction('for', attrs={'iv': output, 'extent': count}, body=outer)]

    def indexed_vertical(self, node):
        source = node.args[0]
        rows, columns = source.shape
        if not columns: return []
        floating = source.dtype.floating
        dtype = 'vf32' if floating else 'vi32'
        scalar = 'f32' if floating else 'i32'
        prefix = 'arm_' if floating else 'arm_integer_'
        splat = 'arm_splat' if floating else 'arm_splat_i32'
        outer, inner = [], []
        chunk, row = self.value('i64'), self.value('i64')
        col = self.binary(outer, 'mul', chunk, self.const(outer, self.lanes))
        pg = self.emit(outer, 'arm_predicate', 'vpred',
                       self.binary(outer, 'sub', self.const(outer, columns), col))
        initial = self.emit(outer, splat, dtype, self.const(outer, 0, scalar))
        unset = self.emit(outer, 'arm_splat_i32', 'vi32', self.const(outer, -1, 'i32'))
        zero = self.emit(outer, 'arm_splat_i32', 'vi32', self.const(outer, 0, 'i32'))
        acc, best = self.value(dtype), self.value('vi32')
        term = self.vector_expression(source, (row, col), 1, pg, inner, {})
        choose = self.emit(inner, prefix + ('gt' if node.op == 'argmax' else 'lt'), 'vpred', pg, term, acc)
        if floating:
            old_number = self.emit(inner, 'arm_eq', 'vpred', pg, acc, acc)
            new_nan = self.emit(inner, 'arm_logical_not', 'vpred', pg,
                                self.emit(inner, 'arm_eq', 'vpred', pg, term, term))
            choose = self.emit(inner, 'arm_logical_and', 'vpred', pg, old_number,
                               self.emit(inner, 'arm_logical_or', 'vpred', pg, new_nan, choose))
        choose = self.emit(inner, 'arm_logical_or', 'vpred', pg, choose,
                           self.emit(inner, 'arm_integer_lt', 'vpred', pg, best, zero))
        index = self.emit(inner, 'arm_splat_i32', 'vi32', self.cast(inner, row, 'i32'))
        update_value = self.emit(inner, 'arm_select' if floating else 'arm_integer_select', dtype,
                                 pg, choose, term, acc)
        update_index = self.emit(inner, 'arm_integer_select', 'vi32', pg, choose, index, best)
        result = self.value('vi32')
        outer.append(Instruction('reduce_group', args=(update_value, update_index), attrs={
            'iv': row, 'extent': rows, 'accs': (acc, best),
            'results': (self.value(dtype), result), 'initials': (initial, unset)}, body=inner))
        offset = self.binary(outer, 'add', col,
                             self.workspace_base(outer, self.materialized[node][0], unit=4))
        outer.append(Instruction('arm_workspace_store_i32', args=(pg, offset, result)))
        return [Instruction('for', attrs={'iv': chunk, 'extent': (columns + self.lanes - 1) // self.lanes}, body=outer)]
