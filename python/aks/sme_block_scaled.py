"""Block-K integer partial sums with shared SME packing and vector epilogues."""

from .lowering import Instruction
from .sme_integer import SMEInt8Lowerer


class SMEBlockScaledLowerer(SMEInt8Lowerer):
    def pipeline_scale(self, body, group, slot, im, pm, tiles, words):
        from .sme_k_pipeline import pipeline

        def load(destination, local):
            packed = self.binary(destination, 'add', local, self.binary(destination, 'mul',
                group, self.const(destination, self.groups_per_scale)))
            zero = self.const(destination, 0)
            offset = self.offset(destination, im, packed, zero, zero, 0)
            left = self.emit(destination, 'arm_load_i8', 'vi8', pm, offset)
            right = []
            for _, _, panel, _, _, predicate in tiles:
                offset = self.offset(destination, panel, packed, zero, zero, self.b_base, local=True)
                right.append(self.emit(destination, 'arm_load_i8', 'vi8', predicate, offset))
            return [left], right

        def compute(destination, operands):
            for tile, right in zip(tiles, operands[1]):
                destination.append(Instruction('arm_mopa_i8', args=(pm, tile[5], operands[0][0], right),
                                               attrs={'tile': tile[0] + slot * len(tiles)}))

        # Drain each scale separately: integer sums from different scales must
        # never mix in ZA, including paired groups and padded final K words.
        pipeline(self, body, load, compute, 'vi8', 1, len(tiles), groups=words)

    def scale_setup(self, operand, extent, block, base, left):
        group, outer = self.value("i64"), self.value("i64")
        body = []
        index = self.binary(body, "idiv", outer, self.const(body, block))
        indices = (index, group) if left else (group, index)
        value = self.expression(operand, indices, body, {})
        offset = self.binary(body, "add", self.workspace_base(body, base * 4, unit=4),
                             self.binary(body, "add", self.binary(body, "mul", group, self.const(body, extent)), outer))
        body.append(Instruction("pack_store", args=(offset, value)))
        rows = [Instruction("for", attrs={"iv": outer, "extent": extent}, body=body)]
        return [Instruction("for", attrs={"iv": group, "extent": self.scale_groups}, body=rows)]

    def lower(self):
        if not self.grouped:
            raise ValueError("block-scaled SME lowering requires block-scaled matmul")
        if not self.m or not self.n:
            return self.make_program([], workspace_bytes=0)
        bm, bn, bk = self.schedule.tile
        scale_a = self.workspace_floats
        scale_b = scale_a + self.scale_groups * self.m
        partial_base = scale_b + self.scale_groups * self.n
        self.workspace_floats = partial_base + bm * bn
        self.record_workspace(scale_a * 4, self.scale_groups * self.m * 4, pinned=True)
        self.record_workspace(scale_b * 4, self.scale_groups * self.n * 4, pinned=True)
        self.record_workspace(partial_base * 4, bm * bn * 4, pinned=True)
        rows, columns = [], []
        im, jn = self.value("i64"), self.value("i64")
        mi = self.binary(rows, "mul", im, self.const(rows, bm))
        row_count = self.minimum(rows, self.const(rows, bm),
                                 self.binary(rows, "sub", self.const(rows, self.m), mi))
        pm = self.emit(rows, "arm_predicate_bytes", "vpred8",
                       self.binary(rows, "mul", row_count, self.const(rows, 4)))
        nj = self.binary(columns, "mul", jn, self.const(columns, bn))
        tiles = []
        for tile in range(bn // self.lanes):
            col = self.binary(columns, "add", nj, self.const(columns, tile * self.lanes))
            valid = self.binary(columns, "lt", col, self.column_extent(columns), "bool")
            remaining = self.binary(columns, "sub", self.column_extent(columns), col)
            if self.schedule.k_pipeline:
                remaining = self.emit(columns, 'select', 'i64', valid, remaining, self.const(columns, 0))
            pb = self.emit(columns, "arm_predicate_bytes", "vpred8",
                           self.binary(columns, "mul", remaining, self.const(columns, 4)))
            pn = self.word_predicate(columns, pb)
            panel = self.binary(columns, "idiv", col, self.const(columns, self.lanes))
            if self.schedule.k_pipeline:
                panel = self.emit(columns, 'select', 'i64', valid, panel, self.const(columns, 0))
            col = self.global_column(columns, col)
            tiles.append((tile, col, panel, valid, pn, pb))

        def scratch_offset(body, ri, tile):
            return self.binary(body, "add", self.workspace_base(body, partial_base * 4, unit=4, addend=tile * self.lanes),
                               self.binary(body, "mul", ri, self.const(body, bn)))

        initialize, ri = [], self.value("i64")
        for tile, _, _, valid, pn, _ in tiles:
            nested = []
            zero = self.emit(nested, "arm_splat", "vf32", self.const(nested, 0., "f32"))
            offset = scratch_offset(nested, ri, tile)
            nested.append(Instruction("arm_workspace_store", args=(pn, offset, zero)))
            initialize.append(Instruction("if", args=(valid,), body=nested))
        columns.append(Instruction("for", attrs={"iv": ri, "extent": row_count}, body=initialize))

        def group_loop(width, start, extent, last_words):
            grouped, batch = [Instruction("arm_za_zero")], self.value("i64")
            first = self.binary(grouped, "add", self.const(grouped, start),
                                self.binary(grouped, "mul", batch, self.const(grouped, width)))
            groups = []
            for slot in range(width):
                group = self.binary(grouped, "add", first, self.const(grouped, slot))
                groups.append(group)
                words = last_words if slot == width - 1 else self.groups_per_scale
                if self.schedule.k_pipeline:
                    self.pipeline_scale(grouped, group, slot, im, pm, tiles, words)
                    continue
                chunks, inner = [], []
                chunk, ki = self.value("i64"), self.value("i64")
                chunk_start = self.binary(chunks, "mul", chunk, self.const(chunks, bk // 4))
                count = self.minimum(chunks, self.const(chunks, bk // 4),
                                     self.binary(chunks, "sub", self.const(chunks, words), chunk_start))
                local = self.binary(inner, "add", chunk_start, ki)
                packed_group = self.binary(inner, "add", local,
                                           self.binary(inner, "mul", group, self.const(inner, self.groups_per_scale)))
                a_offset = self.offset(inner, im, packed_group, self.const(inner, 0), self.const(inner, 0), 0)
                av = self.emit(inner, "arm_load_i8", "vi8", pm, a_offset)
                for tile, _, panel, valid, _, pb in tiles:
                    nested = []
                    b_offset = self.offset(nested, panel, packed_group, self.const(nested, 0), self.const(nested, 0), self.b_base, local=True)
                    bv = self.emit(nested, "arm_load_i8", "vi8", pb, b_offset)
                    nested.append(Instruction("arm_mopa_i8", args=(pm, pb, av, bv),
                                              attrs={"tile": tile + slot * len(tiles)}))
                    inner.append(Instruction("if", args=(valid,), body=nested))
                chunks.append(Instruction("for", attrs={"iv": ki, "extent": count}, body=inner))
                grouped.append(Instruction("for", attrs={"iv": chunk,
                    "extent": (words + bk // 4 - 1) // (bk // 4)}, body=chunks))

            exports, ri = [], self.value("i64")
            row = self.binary(exports, "add", mi, ri)
            for tile, col, _, valid, pn, _ in tiles:
                nested = []
                offset = scratch_offset(nested, ri, tile)
                result = self.emit(nested, "arm_workspace_load", "vf32", pn, offset, splat=False)
                # Separate ZA tiles retain each scale's integer partial sum.
                # Add in semantic K order, with one scratch update per pair.
                for slot, group in enumerate(groups):
                    integer = self.za_row(nested, pn, ri, tile + slot * len(tiles), integer=True)
                    value = self.emit(nested, "arm_i32_to_f32", "vf32", pn, integer)
                    a_offset = self.binary(nested, "add", self.workspace_base(nested, scale_a * 4, unit=4),
                                           self.binary(nested, "add", self.binary(nested, "mul", group, self.const(nested, self.m)), row))
                    b_offset = self.binary(nested, "add", self.workspace_base(nested, scale_b * 4, unit=4),
                                           self.binary(nested, "add", self.binary(nested, "mul", group, self.const(nested, self.n)), col))
                    left = self.emit(nested, "arm_workspace_load", "vf32", pn, a_offset, splat=True)
                    right = self.emit(nested, "arm_workspace_load", "vf32", pn, b_offset, splat=False)
                    value = self.emit(nested, "arm_mul", "vf32", pn, value, left)
                    value = self.emit(nested, "arm_mul", "vf32", pn, value, right)
                    result = self.emit(nested, "arm_add", "vf32", pn, result, value)
                nested.append(Instruction("arm_workspace_store", args=(pn, offset, result)))
                exports.append(Instruction("if", args=(valid,), body=nested))
            grouped.append(self.za_output_loop(ri, row_count, exports))
            return Instruction("for", attrs={"iv": batch, "extent": extent}, body=grouped)

        width = 2 if self.schedule.pair_scale_groups else 1
        batches, singles = divmod(self.scale_groups, width)
        final_words = self.groups - max(0, self.scale_groups - 1) * self.groups_per_scale
        # Preserve pairing and scale order. Only the final batch can be shorter.
        short_batch = batches > 0 and singles == 0 and final_words < self.groups_per_scale
        full_batches = batches - int(short_batch)
        if full_batches or not short_batch:
            columns.append(group_loop(width, 0, full_batches, self.groups_per_scale))
        if short_batch:
            columns.append(group_loop(width, full_batches * width, 1, final_words))
        if singles:
            columns.append(group_loop(1, batches * width, 1, final_words))

        finish, ri = [], self.value("i64")
        row = self.binary(finish, "add", mi, ri)
        for tile, col, _, valid, pn, _ in tiles:
            nested = []
            offset = scratch_offset(nested, ri, tile)
            value = self.emit(nested, "arm_workspace_load", "vf32", pn, offset, splat=False)
            value = self.epilogue(self.output, row, col, pn, value, nested, {self.dot: value})
            position = self.binary(nested, "add", self.binary(nested, "mul", row, self.const(nested, self.n)), col)
            nested.append(Instruction("arm_store", args=(pn, position, value), attrs={"output": 0}))
            finish.append(Instruction("if", args=(valid,), body=nested))
        columns.append(Instruction("for", attrs={"iv": ri, "extent": row_count}, body=finish))
        body = self.output_loops(rows, columns, im, jn)
        setup = self.packing_operands()
        scales = ((0, self.m, scale_a), (1, self.n, scale_b)) if self.scale_groups else ()
        for axis, extent, base in scales:
            node = self.dot.args[axis + 2]
            start = len(setup)
            setup += self.scale_setup(node, extent, self.scale_block[axis], base, axis == 0)
            self.record_preparation(node, base * 4, start, len(setup),
                dict(kind='scale-expansion', shape=node.shape, storage='f32', axis=axis,
                     extent=extent, block=self.scale_block[axis], groups=self.scale_groups,
                     conditional=False))
        setup += self.packing(len(setup))
        return self.make_program(self.prologue + body, setup)
