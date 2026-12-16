"""SME products with shared pointwise and complete-row epilogues."""

from .arm import SMELowerer
from .diagnostics import diagnostic_scope
from .ir import Kernel
from .lowering import Instruction, reduction_identity
from .integer import INTEGER_OPS, lower_integer


class RowEpilogue:
    def emit(self, body, op, dtype, *args, **attrs):
        if op in ('arm_fma', 'arm_fexpa', 'arm_floor', 'arm_ceil', 'arm_trunc', 'arm_round_even'):
            attrs['streaming'] = True
        return super().emit(body, op, dtype, *args, **attrs)

    def validate_rows(self):
        m, n = self.dot.shape
        self.row_reductions = any(node.op in ('sum', 'max', 'min') for node in self.kernel.nodes)
        self.stream_reductions = tuple(node for node in self.kernel.nodes
            if node.op in ('sum', 'max', 'min')) if n > self.schedule.tile[1] else ()
        self.buffered_rows = False
        if self.schedule.math_mode != 'strict':
            raise NotImplementedError('SME row fusion requires strict math semantics')
        allowed = {'input', 'constant', 'transpose', 'index', 'matmul',
                   'add', 'sub', 'mul', 'div', 'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'select',
                   'sqrt', 'abs', 'exp', 'log', 'tanh', 'floor', 'ceil', 'trunc', 'round_even', 'sum', 'max', 'min',
                   'logical_and', 'logical_or', 'logical_xor', 'logical_not', 'broadcast_to'}
        allowed |= INTEGER_OPS
        integer_product = self.dot.dtype.value == 'i32'
        if integer_product:
            allowed.add('cast')
        # Matrix inputs are validated by their product lowerer. Stop at the
        # product, but still reject half-precision values used in the epilogue.
        pending, visited = list(self.kernel.outputs), set()
        while pending:
            node = pending.pop()
            if node is self.dot or node in visited:
                continue
            visited.add(node)
            pending.extend(node.args)
            with diagnostic_scope(node, 'lowering'):
                if node.op not in allowed or node.dtype.value not in ('f32', 'bool', 'i32'):
                    raise NotImplementedError('SME row fusion does not support ' + node.op + '/' + node.dtype.value)
                if node.op == 'cast' and (node.args[0] is not self.dot or node.dtype.value != 'f32'):
                    raise NotImplementedError('SME INT8 row fusion requires a direct INT32-to-FP32 cast')
                if node.dtype.value == 'i32' and node.op not in {
                        'input', 'constant', 'transpose', 'index', 'broadcast_to',
                        'add', 'sub', 'mul', 'select'} | INTEGER_OPS:
                    raise NotImplementedError('SME row fusion does not support integer ' + node.op)
                if node.op in ('transpose', 'index'):
                    self.view(node)
                if node.op in ('sum', 'max', 'min'):
                    if node.args[0].dtype.value != 'f32':
                        raise NotImplementedError('SME row fusion requires FP32 reduction inputs')
                    if node.args[0].shape != (m, n) or node.attr('axis') != 1:
                        raise NotImplementedError('SME row fusion supports last-axis reductions of the matrix shape')
        for output in self.kernel.outputs:
            if not self.row_reductions and output.shape != (m, n):
                raise NotImplementedError('pointwise SME epilogue outputs must match the matrix shape')
            integer_output = integer_product and output.dtype.value == 'i32' and output.shape == (m, n)
            if not integer_output and (output.dtype.value != 'f32' or output.shape not in ((m, n), (m, 1), (m,))):
                raise NotImplementedError('SME row fusion outputs must be FP32 matrices or one value per row')
            self.validate_coordinates(output, self.output_coordinates(output))
        if self.stream_reductions:
            def contains(node, targets, *, stop=()):
                if node in targets:
                    return True
                return node not in stop and any(contains(arg, targets, stop=stop) for arg in node.args)

            for node in self.stream_reductions:
                if contains(node.args[0], self.stream_reductions):
                    self.buffered_rows = True
            for output in self.kernel.outputs:
                if output.shape == (m, n):
                    if contains(output, self.stream_reductions):
                        self.buffered_rows = True
                elif contains(output, (self.dot,), stop=self.stream_reductions):
                    raise NotImplementedError('SME row outputs must consume the product through a reduction')
            if self.buffered_rows:
                from .sme_buffered_rows import can_buffer_rows
                if not can_buffer_rows(self):
                    raise NotImplementedError('SME dependent reductions require the complete row or row-major traversal without column panels')

    @staticmethod
    def coordinates(node, coordinates):
        if not node.shape:
            return ()
        return tuple('zero' if size == 1 else index
                     for size, index in zip(node.shape, coordinates[-len(node.shape):]))

    def output_coordinates(self, node):
        return ('row',) if len(node.shape) == 1 else ('row', 'col')

    def validate_coordinates(self, node, coordinates):
        coordinates = self.coordinates(node, coordinates)
        if node is self.dot:
            if coordinates != self.coordinates(node, ('row', 'col')):
                raise NotImplementedError('SME row fusion cannot access a different product row')
        elif node.op in ('sum', 'max', 'min'):
            expected = self.coordinates(node, ('row', 'zero') if node.attr('keepdims') else ('row',))
            if coordinates != expected:
                raise NotImplementedError('SME row fusion cannot broadcast reduced rows as columns')
            self.validate_coordinates(node.args[0], ('row', 'col'))
        elif node.op not in ('input', 'constant', 'transpose', 'index'):
            for arg in node.args:
                self.validate_coordinates(arg, coordinates)

    def output_row(self, body, row, ri, tile_info):
        if self.buffered_rows:
            from .sme_buffered_rows import output_buffered_row
            return output_buffered_row(self, body, row, ri, tile_info)
        if self.stream_reductions:
            first = self.binary(body, 'eq', tile_info[0][1], self.const(body, 0), 'bool')
            initialize = []
            for index, node in enumerate(self.stream_reductions):
                offset = self.row_state_offset(initialize, row, index)
                identity = self.const(initialize, reduction_identity(node), 'f32')
                initialize.append(Instruction('workspace_store', args=(offset, identity)))
            body.append(Instruction('if', args=(first,), body=initialize))
        if self.dot.shape[1] > self.schedule.tile[1]:
            end = self.binary(body, 'add', tile_info[-1][1], self.const(body, self.lanes-1))
            full = self.binary(body, 'lt', end, self.const(body, self.dot.shape[1]), 'bool')
            complete, tail = [], []
            self.output_segments(complete, row, ri, tile_info)
            body.append(Instruction('if', args=(full,), body=complete))
            # Guard address formation for entire inactive vectors of a tail tile.
            for info in tile_info:
                nested = []
                valid = self.binary(tail, 'lt', info[1], self.const(tail, self.dot.shape[1]), 'bool')
                self.output_segments(nested, row, ri, [info], grouped_exp=False)
                tail.append(Instruction('if', args=(valid,), body=nested))
            partial = self.binary(body, 'eq', full, self.const(body, False, 'bool'), 'bool')
            body.append(Instruction('if', args=(partial,), body=tail))
            return
        self.output_segments(body, row, ri, tile_info)

    def row_state_offset(self, body, row, index):
        offset = self.binary(body, 'add', row, self.const(body, index * self.dot.shape[0]))
        return self.binary(body, 'add', self.workspace_base(body, self.row_state_base),
                           self.binary(body, 'mul', offset, self.const(body, 4)))

    def output_segments(self, body, row, ri, tile_info, *, grouped_exp=True):
        n = self.dot.shape[1]
        segments = []
        # The full row fits one column tile. Omit inactive ZA segments entirely,
        # including address formation for epilogue inputs on empty edge tiles.
        for index, (tile, col, _, predicate) in enumerate(tile_info):
            if index * self.lanes < n:
                value = self.za_row(body, predicate, ri, tile)
                segments.append((col, predicate, value))
        zero = self.const(body, 0)
        single = self.emit(body, 'arm_predicate', 'vpred', self.const(body, 1))
        cache, reductions = {}, {}
        group_count = min(n // self.lanes, len(segments))

        def reduction(node):
            if node in reductions:
                return reductions[node]
            if self.stream_reductions:
                offset = self.row_state_offset(body, row, self.stream_reductions.index(node))
                result = self.emit(body, 'workspace_load', 'f32', offset)
            else:
                result = self.const(body, reduction_identity(node), 'f32')
            for segment, (_, predicate, _) in enumerate(segments):
                value = expression(node.args[0], ('row', 'col'), segment)
                if node.op == 'sum':
                    # Ordered accumulation is valid for both contracts; never
                    # silently reassociate a reduction that requires K order.
                    result = self.emit(body, 'arm_horizontal_sum', 'f32', predicate, result, value)
                else:
                    part = self.emit(body, 'arm_horizontal_' + node.op, 'f32', predicate, value)
                    result = self.emit(body, 'maximum' if node.op == 'max' else 'minimum', 'f32', result, part)
            reductions[node] = result
            if self.stream_reductions:
                body.append(Instruction('workspace_store', args=(offset, result)))
            return result

        def expression(node, coordinates, segment):
            coordinates = self.coordinates(node, coordinates)
            key = node, coordinates, segment
            if key in cache:
                return cache[key]
            col, predicate, accumulator = segments[segment] if segment >= 0 else (zero, single, None)
            if node is self.dot:
                value = accumulator
            elif node.op in ('sum', 'max', 'min'):
                value = self.emit(body, 'arm_splat', 'vf32', reduction(node))
            elif node.op == 'constant':
                if node.dtype.value == 'bool':
                    value = self.emit(body, 'arm_predicate', 'vpred', self.const(body, self.lanes if node.attr('value') else 0))
                elif node.dtype.value == 'i32':
                    value = self.emit(body, 'arm_splat_i32', 'vi32', self.const(body, node.attr('value'), 'i32'))
                else:
                    value = self.emit(body, 'arm_splat', 'vf32', self.const(body, node.attr('value'), 'f32'))
            elif node.op in ('input', 'transpose', 'index'):
                values = {'row': row, 'col': col, 'zero': zero}
                indices = tuple(values[index] for index in coordinates)
                axis = coordinates.index('col') if 'col' in coordinates else -1
                value = self.load_view(node, indices, axis, predicate, body)
            elif node.op == 'broadcast_to':
                value = expression(node.args[0], coordinates, segment)
            elif node.op == 'cast':
                value = self.emit(body, 'arm_i32_to_f32', 'vf32', predicate,
                                  expression(node.args[0], coordinates, segment))
            elif grouped_exp and node.op == 'exp' and 0 <= segment < group_count and group_count > 1:
                # Full vectors share one exceptional-value decision and expose
                # independent polynomial chains. Keep a partial tail predicated.
                from .approximate_exp import group_for_node
                count = group_count
                args = [expression(node.args[0], coordinates, index) for index in range(count)]
                values = group_for_node(node, self, segments[0][1], args, body)
                for index, result in enumerate(values):
                    cache[node, coordinates, index] = result
                return cache[key]
            else:
                args = [expression(arg, coordinates, segment) for arg in node.args]
                if node.op in INTEGER_OPS:
                    value = lower_integer(self, node, args, body, predicate)
                elif node.op in ('exp', 'log', 'tanh'):
                    from .sve_math import exp_f32, log_f32, tanh_f32
                    mode = dict(node.attrs).get('approximation') if node.op == 'exp' else None
                    if mode is not None:
                        from .approximate_exp import lower
                        value = lower(self, predicate, args[0], body, mode)
                    else:
                        value = {'exp': exp_f32, 'log': log_f32, 'tanh': tanh_f32}[node.op](self, predicate, args[0], body)
                elif node.args[-1].dtype.value == 'i32':
                    value = self.emit(body, 'arm_integer_' + node.op,
                                      'vpred' if node.dtype.value == 'bool' else 'vi32', predicate, *args)
                else:
                    value = self.emit(body, 'arm_' + node.op,
                                      'vpred' if node.dtype.value == 'bool' else 'vf32', predicate, *args)
            cache[key] = value
            return value

        for node in self.stream_reductions:
            reduction(node)
        destination = body
        for slot, output in enumerate(self.kernel.outputs):
            body = destination
            if output.shape == self.dot.shape:
                for segment, (col, predicate, _) in enumerate(segments):
                    value = expression(output, self.output_coordinates(output), segment)
                    offset = self.binary(body, 'add', self.binary(body, 'mul', row, self.const(body, n)), col)
                    body.append(Instruction('arm_store_i32' if output.dtype.value == 'i32' else 'arm_store',
                                            args=(predicate, offset, value), attrs={'output': slot}))
            else:
                if self.stream_reductions:
                    last_column = self.binary(body, 'add', segments[-1][0], self.const(body, self.lanes))
                    last = self.binary(body, 'ge', last_column, self.const(body, n), 'bool')
                    body = []
                    destination.append(Instruction('if', args=(last,), body=body))
                    # Expressions emitted under another output's guard cannot
                    # supply SSA values to this guard. Reduction scalars can.
                    cache.clear()
                value = expression(output, self.output_coordinates(output), -1)
                body.append(Instruction('arm_store', args=(single, row, value), attrs={'output': slot}))

    def lower(self):
        m, n = self.dot.shape
        if m and self.buffered_rows:
            from .sme_buffered_rows import row_band_span
            from .sme_row_frontier import export_frontier
            self.buffered_row_span = row_band_span(self)
            self.buffered_row_base = self.reserve_workspace(4 * min(m, self.buffered_row_span) * n, pinned=True)
            self.buffered_frontier = export_frontier(self)
        elif m and self.stream_reductions:
            self.row_state_base = self.reserve_workspace(4 * m * len(self.stream_reductions), pinned=True)
        if m and not n:
            # Empty column reductions still produce nonempty row identities.
            rows, row = [], self.value('i64')
            self.output_row(rows, row, row, [])
            body = [Instruction('for', attrs={'iv': row, 'extent': m}, body=rows)]
            return self.make_program(self.prologue + body, self.packing())
        return super().lower()


class SMERowLowerer(RowEpilogue, SMELowerer):
    def validate_fp32(self, target):
        dots = [node for node in self.kernel.nodes if node.op == 'matmul']
        if len(dots) != 1:
            raise NotImplementedError('SME row fusion requires one FP32 matrix product')
        self.dot = dots[0]
        validated = SMELowerer(Kernel(self.kernel.name, self.dot), self.schedule, target)
        self.computed_operands = validated.computed_operands
        self.validate_rows()


class PackedRowEpilogue(RowEpilogue):
    def validate_epilogue(self):
        if self.schedule.cache_block or self.schedule.za_export_rows != 1:
            raise NotImplementedError('complete-row fusion requires final row-wise ZA export')
        self.validate_rows()

    def output_grid_row(self, body, row, ri, row_tile, column_tiles, words):
        tiles = []
        for column_tile, (column, _, _, _) in enumerate(column_tiles):
            column = self.global_column(body, column)
            tiles.append((row_tile * len(column_tiles) + column_tile, column, None, words[column_tile]))
        self.output_row(body, row, ri, tiles)


from .sme_integer import SMEFloat16Lowerer, SMEBFloat16Lowerer, SMEInt8Lowerer


class SMEInt8RowLowerer(PackedRowEpilogue, SMEInt8Lowerer):
    def za_row(self, body, predicate, row, tile, *, integer=False):
        return super().za_row(body, predicate, row, tile, integer=True)


class SMEFloat16RowLowerer(PackedRowEpilogue, SMEFloat16Lowerer):
    pass


class SMEBFloat16RowLowerer(PackedRowEpilogue, SMEBFloat16Lowerer):
    pass
