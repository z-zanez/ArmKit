"""Shared signed-INT8 SME schedule with four-byte reduction groups."""

from .arm import ArmVectorLowerer
from .lowering import Instruction


class SMEInt8Lowerer(ArmVectorLowerer):
    input_dtype = 'i8'

    def __init__(self, kernel, schedule, target):
        self.target = target
        self.half = self.input_dtype in {'f16', 'bf16'}
        self.group_width = 2 if self.half else 4
        self.element_bytes = 2 if self.half else 1
        self.pack_lanes = 8 if self.half else 16
        if schedule.packing_order != "source" or schedule.pack_rhs:
            raise NotImplementedError("panel packing order currently requires FP32 SME")
        datatype = {'f16': 'sme-f16f32', 'bf16': 'sme-b16f32', 'i8': 'sme-i8i32'}[self.input_dtype]
        target.require("sme", datatype, "sve", "sve2")
        if target.sme_bits is None:
            raise ValueError("INT8 SME requires a verified streaming vector length")
        super().__init__(kernel, schedule, target.sme_bits // 32)
        bm, bn, bk = schedule.tile
        if schedule.panel_columns and schedule.panel_columns % bn:
            raise ValueError('panel_columns must be a multiple of tile N')
        if schedule.panel_rows and schedule.panel_rows % bm:
            raise ValueError('panel_rows must be a multiple of tile M')
        if bm % self.lanes or bn % self.lanes or not 1 <= (bm // self.lanes) * (bn // self.lanes) <= 4 or bk % self.group_width:
            raise ValueError(f"packed SME uses vector-multiple rows/columns, at most four ZA tiles, and K blocks divisible by {self.group_width}")
        if bm != self.lanes and any(node.op == 'block_scaled_matmul' for node in self.kernel.nodes):
            raise NotImplementedError('two-dimensional ZA tiles require raw INT8, FP16 or BF16 products')
        if bk // self.group_width % schedule.reduction_unroll:
            raise ValueError('reduction_unroll must divide the packed groups in a K block')
        if schedule.threads != 1 or schedule.memory != "caller":
            raise NotImplementedError("INT8 SME task/memory runtime is not implemented")
        dots = [node for node in self.kernel.nodes if node.op in {"matmul", "block_scaled_matmul"}]
        if len(dots) != 1 or dots[0].args[0].dtype.value != self.input_dtype:
            raise NotImplementedError(f"packed SME requires one {self.input_dtype} matrix product")
        self.dot, self.output = dots[0], self.kernel.outputs[0]
        self.grouped = self.dot.op == "block_scaled_matmul"
        if schedule.cache_block:
            if self.grouped:
                raise NotImplementedError('cache_block requires raw INT8, FP16 or BF16 products')
            if schedule.tile_group:
                raise NotImplementedError('cache_block replaces tile_group')
            if any(c % t for c, t in zip(schedule.cache_block, schedule.tile)):
                raise ValueError('cache_block extents must be multiples of the corresponding tile extents')
        if schedule.pair_scale_groups and not self.grouped:
            raise ValueError("scale-group pairing requires block-scaled INT8 matmul")
        if schedule.pair_scale_groups and bn // self.lanes > 2:
            raise ValueError("scale-group pairing requires at most two output ZA tiles")
        self.converted = self.dot if self.grouped or self.half else None
        self.validate_epilogue()
        from .sme_operand_fusion import computed_half_operand, computed_int8_operand
        self.packing_lanes = (target.sve_bits or 0) // 32
        for axis, operand in enumerate(self.dot.args):
            if axis < 2 and (computed_half_operand(operand) or computed_int8_operand(operand)):
                if schedule.math_mode != 'strict' or not self.packing_lanes:
                    raise NotImplementedError('computed packed operands require strict math and a verified SVE length')
                if axis == 1 and schedule.direct_rhs:
                    raise NotImplementedError('computed RHS requires packing')
                self.computed_operands.add(operand)
            else:
                self.view(operand)
        self.m, self.n = self.dot.shape
        self.panel_axis = 0 if schedule.panel_rows else 1
        self.panel_width = schedule.panel_rows or schedule.panel_columns
        self.panel_origin = self.value('i64') if self.panel_width else None
        self.panel_extent = self.value('i64') if self.panel_width else None
        self.k = self.dot.args[0].shape[1]
        self.groups = (self.k + self.group_width - 1) // self.group_width
        if self.grouped:
            self.scale_block = self.dot.attr("block")
            self.scale_groups = (self.k + self.scale_block[2] - 1) // self.scale_block[2]
            self.groups_per_scale = max(1, (min(self.k, self.scale_block[2]) + 3) // 4)
            # Each scale starts at a word boundary. The final panel ends at
            # its last live word, even when earlier scales have a wider stride.
            from .scale_words import packed_words
            self.groups = packed_words(self.k, self.scale_block[2])
        a_rows = min(self.m, schedule.panel_rows) if schedule.panel_rows else self.m
        self.a_bytes = ((a_rows + self.lanes - 1) // self.lanes) * self.groups * self.lanes * 4
        self.b_base = ((self.a_bytes + 63) // 64) * 64
        b_columns = min(self.n, schedule.panel_columns) if schedule.panel_columns else self.n
        self.b_bytes = ((b_columns + self.lanes - 1) // self.lanes) * self.groups * self.lanes * 4
        if schedule.direct_rhs:
            self.b_bytes = 0
        self.workspace_floats = (self.b_base + self.b_bytes + 3) // 4
        self.record_workspace(0, self.b_base, pinned=not bool(schedule.panel_rows))
        self.record_workspace(self.b_base, self.b_bytes, pinned=not bool(schedule.panel_columns))

    def validate_epilogue(self):
        if len(self.kernel.outputs) != 1:
            raise NotImplementedError('packed SME requires one output')
        if self.output is not self.dot:
            if self.output.shape != self.dot.shape or self.output.dtype.value != "f32":
                raise NotImplementedError("INT8 SME epilogues must preserve matrix shape and produce FP32")
            if not self.grouped and not self.half:
                conversions = [node for node in self.kernel.nodes
                               if node.op == "cast" and node.args[0] is self.dot and node.dtype.value == "f32"]
                if len(conversions) != 1:
                    raise NotImplementedError("INT8 SME epilogues require a direct INT32-to-FP32 cast")
                self.converted = conversions[0]
            allowed = {"input", "constant", "transpose", "index", "add", "sub", "mul",
                       "div", "lt", "gt", "le", "ge", "eq", "ne", "select", "sqrt", "abs"}
            visited = set()

            def validate(node):
                if node is self.converted or node in visited:
                    return
                visited.add(node)
                if node.op not in allowed or node.dtype.value not in {"f32", "bool"}:
                    raise NotImplementedError(f"INT8 SME epilogue does not support {node.op}/{node.dtype.value}")
                if node.op == "input" and (node.dtype.value != "f32" or len(node.shape) > 2):
                    raise NotImplementedError("INT8 SME epilogue inputs must be FP32 scalar/vector/matrix views")
                for arg in node.args:
                    validate(arg)

            validate(self.output)

    def column_extent(self, body):
        return self.panel_extent if self.schedule.panel_columns else self.const(body, self.n)

    def row_extent(self, body):
        return self.panel_extent if self.schedule.panel_rows else self.const(body, self.m)

    def global_row(self, body, row):
        if self.schedule.panel_rows:
            return self.binary(body, 'add', self.panel_origin, row)
        return row

    def global_column(self, body, column):
        if self.schedule.panel_columns:
            return self.binary(body, 'add', self.panel_origin, column)
        return column

    def offset(self, body, panel, group, lane, byte, base, *, local=False, slab=None):
        axis = 0 if base == 0 else 1
        width = self.schedule.tile[axis] // self.lanes
        total_groups = self.const(body, self.groups) if self.schedule.cache_block else None
        slab_base = None
        if self.schedule.cache_block:
            if slab is None:
                slab_groups = self.schedule.cache_block[2] // self.group_width
                start_k = self.binary(body, 'mul', self.binary(body, 'idiv', group, self.const(body, slab_groups)),
                                      self.const(body, slab_groups))
                total_groups = self.minimum(body, self.const(body, slab_groups),
                                           self.binary(body, 'sub', total_groups, start_k))
            else:
                # The enclosing cache loop already establishes these bounds.
                start_k, total_groups = slab
            group = self.binary(body, 'sub', group, start_k)
            panels = ((self.m if axis == 0 else self.n) + self.lanes - 1) // self.lanes
            slab_base = self.binary(body, 'mul', start_k, self.const(body, panels))
        if self.schedule.packed_layout == 'tile-interleaved' and width > 1:
            # Compact the last partial tile group rather than padding extra panels.
            panels = ((self.m if axis == 0 else self.n) + self.lanes - 1) // self.lanes
            start = self.binary(body, 'mul', self.binary(body, 'idiv', panel, self.const(body, width)),
                                self.const(body, width))
            if axis == self.panel_axis and self.panel_width and local:
                panels = self.binary(body, 'idiv', self.binary(body, 'add', self.panel_extent,
                    self.const(body, self.lanes - 1)), self.const(body, self.lanes))
            else:
                panels = self.const(body, panels)
            remaining = self.binary(body, 'sub', panels, start)
            active = self.minimum(body, self.const(body, width), remaining)
            storage_start = start
            if axis == self.panel_axis and self.panel_width and not local:
                storage_start = self.binary(body, 'rem', start, self.const(body, self.panel_width // self.lanes))
            value = self.binary(body, 'add', self.binary(body, 'mul', storage_start, total_groups or self.const(body, self.groups)),
                                self.binary(body, 'mul', group, active))
            value = self.binary(body, 'add', value, self.binary(body, 'sub', panel, start))
        else:
            if axis == self.panel_axis and self.panel_width and not local:
                panel = self.binary(body, 'rem', panel, self.const(body, self.panel_width // self.lanes))
            value = self.binary(body, "add", self.binary(body, "mul", panel, total_groups or self.const(body, self.groups)), group)
        if slab_base is not None:
            value = self.binary(body, 'add', slab_base, value)
        value = self.binary(body, "add", self.binary(body, "mul", value, self.const(body, self.lanes)), lane)
        if self.half: byte = self.binary(body, 'mul', byte, self.const(body, 2))
        value = self.binary(body, "add", self.binary(body, "mul", value, self.const(body, 4)), byte)
        return self.binary(body, "add", value, self.workspace_base(body, base))

    def pack_scalar(self, operand, outer_axis, base):
        extent = operand.shape[outer_axis]
        dimensions = ((extent + self.lanes - 1) // self.lanes, self.groups, self.lanes, self.group_width)
        variables = [self.value("i64") for _ in dimensions]
        panel, group, lane, byte = variables
        element = []
        outer = self.binary(element, "add", self.binary(element, "mul", panel, self.const(element, self.lanes)), lane)
        reduction = self.binary(element, "add", self.binary(element, "mul", group, self.const(element, self.group_width)), byte)
        within = self.const(element, True, "bool")
        if self.grouped:
            scale_group = self.binary(element, "idiv", group, self.const(element, self.groups_per_scale))
            local_group = self.binary(element, "rem", group, self.const(element, self.groups_per_scale))
            local_k = self.binary(element, "add", self.binary(element, "mul", local_group, self.const(element, 4)), byte)
            within = self.binary(element, "lt", local_k, self.const(element, self.scale_block[2]), "bool")
            reduction = self.binary(element, "add", local_k,
                                    self.binary(element, "mul", scale_group, self.const(element, self.scale_block[2])))
        outer_valid = self.binary(element, "lt", outer, self.const(element, extent), "bool")
        reduction_valid = self.binary(element, "lt", reduction, self.const(element, self.k), "bool")
        valid = self.binary(element, "and", outer_valid, reduction_valid, "bool")
        valid = self.binary(element, "and", valid, within, "bool")
        position = self.offset(element, panel, group, lane, byte, base)
        if self.half: position = self.binary(element, 'idiv', position, self.const(element, 2))
        nonzero = []
        indices = (outer, reduction) if outer_axis == 0 else (reduction, outer)
        value = self.expression(operand, indices, nonzero, {})
        nonzero.append(Instruction("pack_store", args=(position, value)))
        element.append(Instruction("if", args=(valid,), body=nonzero))
        invalid = self.binary(element, "eq", valid, self.const(element, False, "bool"), "bool")
        zero_body = []
        zero = self.const(zero_body, 0, self.input_dtype)
        zero_body.append(Instruction("pack_store", args=(position, zero)))
        element.append(Instruction("if", args=(invalid,), body=zero_body))
        body = element
        for variable, size in reversed(list(zip(variables[1:], dimensions[1:]))):
            body = [Instruction("for", attrs={"iv": variable, "extent": size}, body=body)]
        return self.pack_outer_loop(outer_axis, panel, 0, dimensions[0] * self.lanes, self.lanes, body)

    def pack_outer_loop(self, axis, variable, start, stop, step, body):
        if axis != self.panel_axis or not self.panel_width:
            return [Instruction('for', attrs={'iv': variable, 'extent': (stop - start) // step}, body=body)]
        from .sme_panel import pack_outer_loop
        return pack_outer_loop(self, variable, start, stop, step, body)

    def pack_aligned(self, operand, outer_axis, base, vectorize):
        if self.half: return self.pack_half_aligned(operand, outer_axis, base, vectorize)
        if vectorize and self.schedule._int8_vector_pack and not self.grouped:
            from .int8_vector_pack import region
            prepared = region(self, operand, outer_axis, base,
                              0, operand.shape[outer_axis], 0, self.groups)
            if prepared is not None:
                return prepared
        leaf, _ = self.view(operand)
        panel, group, lane = (self.value("i64") for _ in range(3))
        body = []
        lane_start = self.binary(body, "mul", lane, self.const(body, 16)) if vectorize else lane
        outer = self.binary(body, "add", self.binary(body, "mul", panel, self.const(body, self.lanes)), lane_start)
        reduction = self.binary(body, "mul", group, self.const(body, 4))
        destination = self.offset(body, panel, group, lane_start, self.const(body, 0), base)

        def index(k):
            return (outer, k) if outer_axis == 0 else (k, outer)

        if not vectorize:
            source = self.view_offset(operand, index(reduction), body)
            body.append(Instruction("pack_copy4bytes", args=(destination, source), attrs={"input": self.inputs[leaf]}))
        else:
            vectors = []
            for k in range(4):
                source = self.view_offset(operand, index(self.binary(body, "add", reduction, self.const(body, k))), body)
                vectors.append(self.emit(body, "pack_load16bytes", "v16i8", source, input=self.inputs[leaf]))

            def shuffle(a, b, mask):
                return self.emit(body, "shuffle16bytes", "v16i8", a, b, mask=mask)

            # Interleave four K rows so each packed word contains one column's
            # four signed bytes, the arrangement consumed by SMOPA.
            lo = tuple(i for pair in zip(range(8), range(16, 24)) for i in pair)
            hi = tuple(i + 8 for i in lo)
            pairs = [(shuffle(vectors[0], vectors[1], mask), shuffle(vectors[2], vectors[3], mask))
                     for mask in (lo, hi)]
            for pair_id, (first, second) in enumerate(pairs):
                for half in range(2):
                    mask = tuple(i for j in range(half * 8, half * 8 + 8, 2) for i in (j, j + 1, j + 16, j + 17))
                    value = shuffle(first, second, mask)
                    offset = self.binary(body, "add", destination, self.const(body, (pair_id * 2 + half) * 16))
                    body.append(Instruction("pack_store16bytes", args=(offset, value)))
        loops = ((panel, operand.shape[outer_axis] // self.lanes), (group, self.groups),
                 (lane, self.lanes // 16 if vectorize else self.lanes))
        for variable, size in reversed(loops[1:]):
            body = [Instruction("for", attrs={"iv": variable, "extent": size}, body=body)]
        body = self.pack_outer_loop(outer_axis, panel, 0, operand.shape[outer_axis], self.lanes, body)
        if vectorize:
            from .packing_tiles import slab_contiguous_words
            body = slab_contiguous_words(self, body)
        return body

    def pack(self, operand, outer_axis, base):
        if self.schedule._int8_pack_regions:
            from .int8_pack_regions import lower
            prepared = lower(self, operand, outer_axis, base)
            if prepared is not None:
                return prepared
        if operand in self.computed_operands:
            from .sme_operand_fusion import pack_word_expression
            return pack_word_expression(self, operand, outer_axis, base)
        if self.groups * self.group_width != self.k or operand.shape[outer_axis] % self.lanes:
            return self.pack_scalar(operand, outer_axis, base)
        body = []
        direct_k = self.direct_view(operand, 1 - outer_axis, body)
        if self.lanes % self.pack_lanes == 0:
            direct_outer = self.direct_view(operand, outer_axis, body)
            body.append(Instruction("if", args=(direct_outer,), body=self.pack_aligned(operand, outer_axis, base, True)))
            not_outer = self.binary(body, "eq", direct_outer, self.const(body, False, "bool"), "bool")
            direct_k = self.binary(body, "and", not_outer, direct_k, "bool")
            unsupported = self.binary(body, "and", not_outer,
                                      self.binary(body, "eq", direct_k, self.const(body, False, "bool"), "bool"), "bool")
        else:
            unsupported = self.binary(body, "eq", direct_k, self.const(body, False, "bool"), "bool")
        body.append(Instruction("if", args=(direct_k,), body=self.pack_aligned(operand, outer_axis, base, False)))
        body.append(Instruction("if", args=(unsupported,), body=self.pack_scalar(operand, outer_axis, base)))
        return body

    def output_loops(self, rows, columns, im, jn):
        bm, bn, _ = self.schedule.tile
        if self.panel_width:
            from .sme_panel import panel_output_loops
            return panel_output_loops(self, rows, columns, im, jn)
        rows, columns = self.outline_output_tile(rows, columns, im, jn)
        if self.schedule.tile_group:
            return self.grouped_output_loops(rows, columns, im, jn, self.m, self.n)
        if self.schedule.tile_order == "column-major":
            # Output tiles are independent; keep each tile's K order intact.
            rows.extend(columns)
            column = [Instruction("for", attrs={"iv": im, "extent": (self.m + bm - 1) // bm}, body=rows)]
            return [Instruction("for", attrs={"iv": jn, "extent": (self.n + bn - 1) // bn}, body=column)]
        rows.append(Instruction("for", attrs={"iv": jn, "extent": (self.n + bn - 1) // bn}, body=columns))
        return [Instruction("for", attrs={"iv": im, "extent": (self.m + bm - 1) // bm}, body=rows)]

    def packing_operands(self):
        if not self.groups:
            return []
        setup = []
        for axis, base in ((0, 0), (1, self.b_base)):
            if (axis == self.panel_axis and self.panel_width) or (axis == 1 and self.schedule.direct_rhs):
                continue
            node = self.dot.args[axis]
            start = len(setup)
            setup += self.pack(node, axis, base)
            self.record_preparation(node, base, start, len(setup),
                dict(kind='computed-words' if node in self.computed_operands else 'sme-words',
                     shape=node.shape, storage=self.input_dtype,
                     axis=axis, lanes=self.lanes, groups=self.groups,
                     group_width=self.group_width,
                     scale_k=self.scale_block[2] if self.grouped else 0,
                     groups_per_scale=self.groups_per_scale if self.grouped else 0,
                     **({'tile_panels': self.schedule.tile[axis] // self.lanes}
                        if self.schedule.packed_layout == 'tile-interleaved' else {}),
                     **({'cache_k': self.schedule.cache_block[2]} if self.schedule.cache_block else {}),
                     conditional=False))
        return setup

    def word_predicate(self, body, packed):
        # Each output lane spans a complete packed word. Sampling its first
        # predicate bit preserves the active columns without another WHILELT.
        return self.emit(body, 'arm_predicate_words', 'vpred', packed,
                         element_bits=16 if self.half else 8)

    def continuous_reduction(self):
        return (self.panel_width or self.schedule.direct_rhs or self.schedule.k_pipeline
                or (self.input_dtype == 'f16' and self.schedule.za_pack
                    and self.schedule.tile[2] >= self.k))

    def reduction_bounds(self, body, block):
        if self.continuous_reduction():
            # Raw products have no numerical boundary at tile K. Keep one
            # ordered packed-word stream instead of nested block/tail loops.
            return self.const(body, 0), self.const(body, self.groups)
        first = self.binary(body, 'mul', block, self.const(body, self.schedule.tile[2] // self.group_width))
        count = self.minimum(body, self.const(body, self.schedule.tile[2] // self.group_width),
                             self.binary(body, 'sub', self.const(body, self.groups), first))
        return first, count

    def append_reduction(self, columns, block, body):
        if self.continuous_reduction():
            columns.extend(body)
        else:
            bk = self.schedule.tile[2]
            columns.append(Instruction('for', attrs={'iv': block, 'extent': (self.k + bk - 1) // bk}, body=body))

    def packed_reduction_loop(self, iv, extent, body, updates):
        attrs = {'iv': iv, 'extent': extent}
        # The selected ZA grid and explicit K unroll already expose independent
        # work. Bound additional backend expansion of these instruction groups.
        if updates >= 4:
            attrs['unroll'] = False
        return Instruction('for', attrs=attrs, body=body)

    def lower(self):
        if getattr(self, 'banked_column_exports', False):
            from .column_banks import lower
            return lower(self)
        if self.grouped:
            raise ValueError("block-scaled products require their partial-sum lowering")
        if not self.m or not self.n:
            return self.make_program([], workspace_bytes=0)
        if self.schedule.cache_block:
            from .sme_cache_block import lower_cache_block
            return lower_cache_block(self)
        if (self.schedule.tile[0] != self.lanes or self.schedule.load_ahead or self.schedule.direct_rhs
                or self.schedule.panel_rows or self.schedule.k_pipeline or self.schedule.za_export_rows != 1):
            return self.lower_grid()
        bm, bn, bk = self.schedule.tile
        rows, columns = [], []
        im, jn = self.value("i64"), self.value("i64")
        mi = self.binary(rows, "mul", im, self.const(rows, bm))
        row_count = self.minimum(rows, self.const(rows, bm),
                                 self.binary(rows, "sub", self.const(rows, self.m), mi))
        predicate_op, predicate_type = ('arm_predicate_halfs','vpred16') if self.half else ('arm_predicate_bytes','vpred8')
        load_op, vector_type = {'f16': ('arm_load_f16', 'vf16'),
                               'bf16': ('arm_load_bf16', 'vbf16'),
                               'i8': ('arm_load_i8', 'vi8')}[self.input_dtype]
        pm = self.emit(rows, predicate_op, predicate_type,
                       self.binary(rows, "mul", row_count, self.const(rows, self.group_width)))
        nj = self.binary(columns, "mul", jn, self.const(columns, bn))
        columns.append(Instruction("arm_za_zero"))
        tile_info = []
        for tile in range(bn // self.lanes):
            col = self.binary(columns, "add", nj, self.const(columns, tile * self.lanes))
            valid = self.binary(columns, "lt", col, self.column_extent(columns), "bool")
            remaining = self.binary(columns, "sub", self.column_extent(columns), col)
            byte_count = self.binary(columns, "mul", remaining, self.const(columns, self.group_width))
            bytes_pred = self.emit(columns, predicate_op, predicate_type, byte_count)
            words = self.word_predicate(columns, bytes_pred)
            panel = self.binary(columns, "idiv", col, self.const(columns, self.lanes))
            col = self.global_column(columns, col)
            tile_info.append((tile, col, panel, valid, words, bytes_pred))
        groups, inner = [], []
        kg, ki = self.value("i64"), self.value("i64")
        first, count = self.reduction_bounds(groups, kg)
        def accumulate(body, group):
            a_offset = self.offset(body, im, group, self.const(body, 0), self.const(body, 0), 0)
            av = self.emit(body, load_op, vector_type, pm, a_offset)
            for tile, col, panel, valid, words, bytes_pred in tile_info:
                contribution = []
                b_offset = self.offset(contribution, panel, group, self.const(contribution, 0),
                                       self.const(contribution, 0), self.b_base, local=True)
                bv = self.emit(contribution, load_op, vector_type, bytes_pred, b_offset)
                contribution.append(Instruction('arm_mopa_' + self.input_dtype,
                    args=(pm, bytes_pred, av, bv), attrs={"tile": tile}))
                body.append(Instruction("if", args=(valid,), body=contribution))

        unroll = self.schedule.reduction_unroll
        if unroll == 1:
            group = self.binary(inner, "add", first, ki)
            accumulate(inner, group)
            groups.append(self.packed_reduction_loop(ki, count, inner, len(tile_info)))
        else:
            # Full chunks preserve each tile's K order; the separate tail never
            # loads beyond the packed workspace, including odd logical K.
            chunks = self.binary(groups, 'idiv', count, self.const(groups, unroll))
            base = self.binary(inner, 'add', first,
                               self.binary(inner, 'mul', ki, self.const(inner, unroll)))
            for step in range(unroll):
                accumulate(inner, self.binary(inner, 'add', base, self.const(inner, step)))
            groups.append(self.packed_reduction_loop(ki, chunks, inner, len(tile_info) * unroll))
            tail, tail_iv = [], self.value('i64')
            complete = self.binary(groups, 'mul', chunks, self.const(groups, unroll))
            remaining = self.binary(groups, 'sub', count, complete)
            group = self.binary(tail, 'add', first,
                                self.binary(tail, 'add', complete, tail_iv))
            accumulate(tail, group)
            groups.append(self.packed_reduction_loop(tail_iv, remaining, tail, len(tile_info)))
        self.append_reduction(columns, kg, groups)
        result_rows, ri = [], self.value("i64")
        row = self.binary(result_rows, "add", mi, ri)
        self.output_row(result_rows, row, ri,
                        [(tile, col, valid, words) for tile, col, _, valid, words, _ in tile_info])
        columns.append(self.za_output_loop(ri, row_count, result_rows))
        body = self.output_loops(rows, columns, im, jn)
        setup = self.packing_operands()
        setup += self.packing(len(setup))
        return self.make_program(self.prologue + body, setup)

    def output_row(self, result_rows, row, ri, tile_info):
        for tile, col, valid, words in tile_info:
            output = []
            value = self.za_row(output, words, ri, tile, integer=not self.half)
            if self.converted is not None:
                floating = value if self.half else self.emit(output, "arm_i32_to_f32", "vf32", words, value)
                value = self.epilogue(self.output, row, col, words, floating, output,
                                      {self.converted: floating})
            position = self.binary(output, "add", self.binary(output, "mul", row, self.const(output, self.n)), col)
            store = "arm_store" if self.converted is not None else "arm_store_i32"
            output.append(Instruction(store, args=(words, position, value), attrs={"output": 0}))
            result_rows.append(Instruction("if", args=(valid,), body=output))

    def lower_grid(self):
        """Reuse each packed vector across a rectangular grid of ZA tiles."""
        bm, bn, bk = self.schedule.tile
        nr, nc = bm // self.lanes, bn // self.lanes
        rows, columns = [], []
        im, jn = self.value('i64'), self.value('i64')
        mi = self.binary(rows, 'mul', im, self.const(rows, bm))
        nj = self.binary(columns, 'mul', jn, self.const(columns, bn))
        predicate_op, predicate_type = ('arm_predicate_halfs', 'vpred16') if self.half else ('arm_predicate_bytes', 'vpred8')
        load_op, vector_type = {'f16': ('arm_load_f16', 'vf16'), 'bf16': ('arm_load_bf16', 'vbf16'),
                               'i8': ('arm_load_i8', 'vi8')}[self.input_dtype]

        def axis(body, start, extent, count, rhs=False):
            result = []
            def limit():
                return self.column_extent(body) if rhs else self.row_extent(body)
            for tile in range(count):
                position = self.binary(body, 'add', start, self.const(body, tile * self.lanes))
                valid = self.binary(body, 'lt', position, limit(), 'bool')
                remaining = self.minimum(body, self.const(body, self.lanes),
                                         self.binary(body, 'sub', limit(), position))
                active = self.emit(body, 'select', 'i64', valid, remaining, self.const(body, 0))
                predicate = self.emit(body, predicate_op, predicate_type,
                                      self.binary(body, 'mul', active, self.const(body, self.group_width)))
                panel = self.binary(body, 'idiv', position, self.const(body, self.lanes))
                # Inactive edge tiles use an in-bounds address with an empty mask.
                panel = self.emit(body, 'select', 'i64', valid, panel, self.const(body, 0))
                result.append((position, active, predicate, panel))
            return result

        a_tiles = axis(rows, mi, self.m, nr)
        b_tiles = axis(columns, nj, self.n, nc, rhs=True)
        words = [self.word_predicate(columns, item[2]) for item in b_tiles]
        columns.append(Instruction('arm_za_zero'))
        groups, inner = [], []
        kg, ki = self.value('i64'), self.value('i64')
        first, count = self.reduction_bounds(groups, kg)

        def load_group(body, group):
            operands = []
            for tiles, base in ((a_tiles, 0), (b_tiles, self.b_base)):
                if tiles is b_tiles and self.schedule.direct_rhs:
                    from .sme_direct_rhs import load_rhs
                    operands.append(load_rhs(self, body, group, b_tiles))
                    continue
                vectors = []
                for _, _, predicate, panel in tiles:
                    offset = self.offset(body, panel, group, self.const(body, 0), self.const(body, 0), base, local=True)
                    vectors.append(self.emit(body, load_op, vector_type, predicate, offset))
                operands.append(vectors)
            return operands

        def compute_group(body, operands):
            for r, av in enumerate(operands[0]):
                for c, bv in enumerate(operands[1]):
                    body.append(Instruction('arm_mopa_' + self.input_dtype,
                        args=(a_tiles[r][2], b_tiles[c][2], av, bv), attrs={'tile': r * nc + c}))

        def accumulate(body, group):
            compute_group(body, load_group(body, group))

        unroll = self.schedule.reduction_unroll
        if self.schedule.k_pipeline:
            from .sme_k_pipeline import pipeline
            pipeline(self, groups, load_group, compute_group, vector_type, nr, nc)
        elif unroll == 1:
            accumulate(inner, self.binary(inner, 'add', first, ki))
            groups.append(self.packed_reduction_loop(ki, count, inner, nr * nc))
        else:
            chunks = self.binary(groups, 'idiv', count, self.const(groups, unroll))
            base = self.binary(inner, 'add', first, self.binary(inner, 'mul', ki, self.const(inner, unroll)))
            if not self.schedule.load_ahead:
                for step in range(unroll):
                    accumulate(inner, self.binary(inner, 'add', base, self.const(inner, step)))
            else:
                # Bound live vectors while exposing the next independent loads
                # before the current group's ZA updates. Never cross a K chunk.
                ahead = self.schedule.load_ahead
                pending = {}
                for step in range(unroll):
                    pending[step] = load_group(inner, self.binary(inner, 'add', base, self.const(inner, step)))
                    if step >= ahead:
                        compute_group(inner, pending.pop(step - ahead))
                for operands in pending.values():
                    compute_group(inner, operands)
            groups.append(self.packed_reduction_loop(ki, chunks, inner, nr * nc * unroll))
            tail, ti = [], self.value('i64')
            complete = self.binary(groups, 'mul', chunks, self.const(groups, unroll))
            remaining = self.binary(groups, 'sub', count, complete)
            accumulate(tail, self.binary(tail, 'add', first, self.binary(tail, 'add', complete, ti)))
            groups.append(self.packed_reduction_loop(ti, remaining, tail, nr * nc))
        self.append_reduction(columns, kg, groups)
        if self.schedule.za_export_rows != 1:
            from .sme_export import grouped_export
            grouped_export(self, columns, a_tiles, b_tiles, words)
            body = self.output_loops(rows, columns, im, jn)
            setup = self.packing_operands()
            setup += self.packing(len(setup))
            return self.make_program(self.prologue + body, setup)
        for r, (start, active, _, _) in enumerate(a_tiles):
            output_rows, ri = [], self.value('i64')
            row = self.binary(output_rows, 'add', start, ri)
            row = self.global_row(output_rows, row)
            self.output_grid_row(output_rows, row, ri, r, b_tiles, words)
            columns.append(self.za_output_loop(ri, active, output_rows))
        body = self.output_loops(rows, columns, im, jn)
        setup = self.packing_operands()
        setup += self.packing(len(setup))
        return self.make_program(self.prologue + body, setup)

    def output_grid_row(self, output_rows, row, ri, r, b_tiles, words):
        for c, (col, _, _, _) in enumerate(b_tiles):
            valid = self.binary(output_rows, 'lt', col, self.column_extent(output_rows), 'bool')
            store_body = []
            col = self.global_column(store_body, col)
            value = self.za_row(store_body, words[c], ri, r * len(b_tiles) + c, integer=not self.half)
            if self.converted is not None:
                floating = value if self.half else self.emit(store_body, 'arm_i32_to_f32', 'vf32', words[c], value)
                value = self.epilogue(self.output, row, col, words[c], floating, store_body,
                                      {self.converted: floating})
            # Empty column tiles must not form an out-of-range output pointer.
            position = self.binary(store_body, 'add', self.binary(store_body, 'mul', row, self.const(store_body, self.n)), col)
            store_body.append(Instruction('arm_store' if self.converted is not None else 'arm_store_i32',
                                          args=(words[c], position, value), attrs={'output': 0}))
            output_rows.append(Instruction('if', args=(valid,), body=store_body))


class SMEFloat16Lowerer(SMEInt8Lowerer):
    """Two FP16 K terms per packed word, accumulated into FP32 ZA tiles."""
    input_dtype = 'f16'

    def pack(self, operand, outer_axis, base):
        if operand in self.computed_operands:
            from .sme_operand_fusion import pack_half_expression
            return pack_half_expression(self, operand, outer_axis, base)
        extent = operand.shape[outer_axis]
        # A singleton outer dimension has no vector interior; the original
        # scalar loop folds its padded lanes more efficiently than split loops.
        if extent == 1:
            return self.pack_scalar(operand, outer_axis, base)
        if self.k % 2 == 0 and extent % self.lanes == 0:
            return super().pack(operand, outer_axis, base)
        padded = (extent + self.lanes - 1) // self.lanes * self.lanes
        pairs = self.k // 2

        def region(start, stop, first, last, mode):
            return self.pack_half_region(operand, outer_axis, base, start, stop, first, last, mode)

        # Complete K pairs and complete outer vectors remain unmasked. Only
        # the boundary regions use scalar loads and zero padding.
        copy = region(0, extent, 0, pairs, 'copy')
        copy += region(extent, padded, 0, pairs, 'scalar')
        body = []
        direct_k = self.direct_view(operand, 1 - outer_axis, body)
        if self.lanes % 8 == 0 and extent >= 8:
            complete = extent // 8 * 8
            vector = region(0, complete, 0, pairs, 'vector')
            vector += region(complete, padded, 0, pairs, 'scalar')
            direct_outer = self.direct_view(operand, outer_axis, body)
            vector += region(0, padded, pairs, self.groups, 'scalar')
            body.append(Instruction('if', args=(direct_outer,), body=vector))
            not_outer = self.binary(body, 'eq', direct_outer, self.const(body, False, 'bool'), 'bool')
            direct_k = self.binary(body, 'and', not_outer, direct_k, 'bool')
            fallback = self.binary(body, 'and', not_outer,
                                  self.binary(body, 'eq', direct_k, self.const(body, False, 'bool'), 'bool'), 'bool')
        else:
            fallback = self.binary(body, 'eq', direct_k, self.const(body, False, 'bool'), 'bool')
        copy += region(0, padded, pairs, self.groups, 'scalar')
        body.append(Instruction('if', args=(direct_k,), body=copy))
        body.append(Instruction('if', args=(fallback,), body=self.pack_scalar(operand, outer_axis, base)))
        return body

    def pack_half_region(self, operand, outer_axis, base, start, stop, first, last, mode):
        if start == stop or first == last: return []
        if (self.schedule.za_pack and mode == 'copy' and start % self.lanes == 0
                and stop - start >= self.lanes and last - first >= self.lanes):
            from .sme_za_pack import transpose_words
            outer_end = start + (stop - start) // self.lanes * self.lanes
            group_end = first + (last - first) // self.lanes * self.lanes
            body = transpose_words(self, operand, outer_axis, base, start, outer_end, first, group_end)
            body += self.pack_half_region(operand, outer_axis, base, start, outer_end, group_end, last, mode)
            body += self.pack_half_region(operand, outer_axis, base, outer_end, stop, first, last, mode)
            return body
        if mode == 'copy' and self.lanes % 4 == 0 and start % 4 == 0 and stop - start >= 4 and last - first >= 4:
            outer_end = start + (stop - start) // 4 * 4
            group_end = first + (last - first) // 4 * 4
            body = self.pack_half_transpose(operand, outer_axis, base, start, outer_end, first, group_end)
            body += self.pack_half_region(operand, outer_axis, base, start, outer_end, group_end, last, mode)
            body += self.pack_half_region(operand, outer_axis, base, outer_end, stop, first, last, mode)
            return body
        leaf, _ = self.view(operand)
        width = 8 if mode == 'vector' else 1
        outer_iv, group_iv = self.value('i64'), self.value('i64')
        body = []
        outer = self.binary(body, 'add', self.const(body, start),
                            self.binary(body, 'mul', outer_iv, self.const(body, width)))
        group = self.binary(body, 'add', group_iv, self.const(body, first))
        reduction = self.binary(body, 'mul', group, self.const(body, 2))
        panel = self.binary(body, 'idiv', outer, self.const(body, self.lanes))
        lane = self.binary(body, 'rem', outer, self.const(body, self.lanes))
        destination = self.offset(body, panel, group, lane, self.const(body, 0), base)
        def index(k): return (outer,k) if outer_axis == 0 else (k,outer)
        if mode == 'copy':
            source = self.view_offset(operand, index(reduction), body)
            source = self.binary(body, 'mul', source, self.const(body, 2))
            body.append(Instruction('pack_copy4bytes', args=(destination,source), attrs={'input':self.inputs[leaf]}))
        elif mode == 'vector':
            values = []
            for k in range(2):
                source = self.view_offset(operand,index(self.binary(body,'add',reduction,self.const(body,k))),body)
                values.append(self.emit(body,'pack_load8halfs','v8u16',source,input=self.inputs[leaf]))
            for half in range(2):
                mask = tuple(i for j in range(half*4,half*4+4) for i in (j,j+8))
                value = self.emit(body,'shuffle8halfs','v8u16',*values,mask=mask)
                position = self.binary(body,'add',destination,self.const(body,half*16))
                body.append(Instruction('pack_store8halfs',args=(position,value)))
        else:
            for k in range(2):
                position = self.binary(body, 'add',
                    self.binary(body, 'idiv', destination, self.const(body, 2)), self.const(body, k))
                current = self.binary(body, 'add', reduction, self.const(body, k))
                valid = self.binary(body, 'and',
                    self.binary(body, 'lt', outer, self.const(body, operand.shape[outer_axis]), 'bool'),
                    self.binary(body, 'lt', current, self.const(body, self.k), 'bool'), 'bool')
                nonzero = []
                value = self.expression(operand, index(current), nonzero, {})
                nonzero.append(Instruction('pack_store', args=(position,value)))
                body.append(Instruction('if', args=(valid,), body=nonzero))
                invalid = self.binary(body, 'eq', valid, self.const(body, False, 'bool'), 'bool')
                zero = []
                value = self.const(zero, 0, self.input_dtype)
                zero.append(Instruction('pack_store', args=(position,value)))
                body.append(Instruction('if', args=(invalid,), body=zero))
        body = [Instruction('for', attrs={'iv': group_iv, 'extent': last-first}, body=body)]
        return self.pack_outer_loop(outer_axis, outer_iv, start, stop, width, body)

    def pack_half_transpose(self, operand, outer_axis, base, start, stop, first, last):
        """Transpose four rows of four packed words without interpreting FP bits."""
        leaf, _ = self.view(operand)
        outer_iv, group_iv = self.value('i64'), self.value('i64')
        body = []
        outer = self.binary(body, 'add', self.const(body, start), self.binary(body, 'mul', outer_iv, self.const(body, 4)))
        group = self.binary(body, 'add', self.const(body, first), self.binary(body, 'mul', group_iv, self.const(body, 4)))
        reduction = self.binary(body, 'mul', group, self.const(body, 2))
        vectors = []
        for row in range(4):
            index = self.binary(body, 'add', outer, self.const(body, row))
            indices = (index, reduction) if outer_axis == 0 else (reduction, index)
            source = self.binary(body, 'mul', self.view_offset(operand, indices, body), self.const(body, 2))
            vectors.append(self.emit(body, 'pack_load16bytes', 'v16i8', source, input=self.inputs[leaf]))

        def shuffle(left, right, mask):
            return self.emit(body, 'shuffle16bytes', 'v16i8', left, right, mask=mask)

        low = tuple(i for word in (0, 4) for i in (*range(word, word + 4), *range(word + 16, word + 20)))
        panel = self.binary(body, 'idiv', outer, self.const(body, self.lanes))
        lane = self.binary(body, 'rem', outer, self.const(body, self.lanes))
        for pair, mask in enumerate((low, tuple(i + 8 for i in low))):
            left = shuffle(vectors[0], vectors[1], mask)
            right = shuffle(vectors[2], vectors[3], mask)
            for half in range(2):
                mask = tuple(range(half * 8, half * 8 + 8)) + tuple(range(16 + half * 8, 24 + half * 8))
                value = shuffle(left, right, mask)
                current = self.binary(body, 'add', group, self.const(body, pair * 2 + half))
                destination = self.offset(body, panel, current, lane, self.const(body, 0), base)
                body.append(Instruction('pack_store16bytes', args=(destination, value)))
        body = [Instruction('for', attrs={'iv': group_iv, 'extent': (last - first) // 4}, body=body)]
        return self.pack_outer_loop(outer_axis, outer_iv, start, stop, 4, body)

    def pack_half_aligned(self, operand, outer_axis, base, vectorize):
        if not vectorize and self.lanes % 4 == 0 and self.groups >= 4:
            return self.pack_half_region(operand, outer_axis, base, 0, operand.shape[outer_axis], 0, self.groups, 'copy')
        leaf, _ = self.view(operand)
        panel, group, lane = (self.value('i64') for _ in range(3))
        body = []
        start = self.binary(body,'mul',lane,self.const(body,8)) if vectorize else lane
        outer = self.binary(body,'add',self.binary(body,'mul',panel,self.const(body,self.lanes)),start)
        reduction = self.binary(body,'mul',group,self.const(body,2))
        destination = self.offset(body,panel,group,start,self.const(body,0),base)
        def index(k): return (outer,k) if outer_axis == 0 else (k,outer)
        if not vectorize:
            source = self.view_offset(operand,index(reduction),body)
            source = self.binary(body,'mul',source,self.const(body,2))
            body.append(Instruction('pack_copy4bytes',args=(destination,source),attrs={'input':self.inputs[leaf]}))
        else:
            values = []
            for k in range(2):
                source = self.view_offset(operand,index(self.binary(body,'add',reduction,self.const(body,k))),body)
                values.append(self.emit(body,'pack_load8halfs','v8u16',source,input=self.inputs[leaf]))
            for half in range(2):
                mask = tuple(i for j in range(half*4,half*4+4) for i in (j,j+8))
                value = self.emit(body,'shuffle8halfs','v8u16',*values,mask=mask)
                position = self.binary(body,'add',destination,self.const(body,half*16))
                body.append(Instruction('pack_store8halfs',args=(position,value)))
        loops = ((panel,operand.shape[outer_axis]//self.lanes),(group,self.groups),
                 (lane,self.lanes//8 if vectorize else self.lanes))
        for variable,size in reversed(loops[1:]):
            body = [Instruction('for',attrs={'iv':variable,'extent':size},body=body)]
        body = self.pack_outer_loop(outer_axis, panel, 0, operand.shape[outer_axis], self.lanes, body)
        if vectorize:
            from .packing_tiles import slab_contiguous_words
            body = slab_contiguous_words(self, body)
        return body


class SMEBFloat16Lowerer(SMEFloat16Lowerer):
    """Bitwise halfword packing with explicitly requested BFDotAdd semantics."""
    input_dtype = 'bf16'

    def __init__(self, kernel, schedule, target):
        if schedule.bf16_mode != 'sme-standard':
            raise ValueError('BF16 SME requires explicit bf16_mode="sme-standard"; strict BF16 uses scalar/SVE')
        super().__init__(kernel, schedule, target)
