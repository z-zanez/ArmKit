"""Shared Arm tile scheduling, independent of either code generator."""

from .lowering import Instruction, Lowerer
from .schedule import Schedule
from .transforms import common_subexpressions
from .indexing import index_map
import math
from .diagnostics import diagnose, diagnostic_scope


def _direct_pointwise_view(lowerer, node):
    from .partition import POINTWISE
    from .pointwise_groups import uses_groups
    from .cache_local_pointwise import uses_split
    if (lowerer.schedule.matrix_engine != 'sve' or (lowerer.schedule.vector_loop != 'masked'
            and not uses_groups(lowerer.kernel, lowerer.schedule, lowerer.lanes)
            and not uses_split(lowerer.kernel, lowerer.schedule, lowerer.lanes))
            or len(lowerer.kernel.outputs) != 1):
        return False
    output = lowerer.kernel.outputs[0]
    if math.prod(node.shape) != math.prod(output.shape):
        return False
    # Only checked arithmetic groups retain the cheap short-stride alternative.
    allowed = (POINTWISE - {'after', 'exp', 'log', 'tanh', 'sin', 'cos', 'pow'}) | {'input', 'constant', 'arange', 'transpose', 'index', 'reshape'}
    return all(value.op in allowed for value in lowerer.kernel.nodes)


def _vector_packing_supported(lowerer, node):
    # Keep preceding paths where the typed-vector prototype lacked a benefit.
    return (node.dtype.value == 'f32' or
            (lowerer.schedule.matrix_engine == 'sve' and
             node.dtype.value in {'i32', 'bool', 'bf16'}))


def _cache_packing_supported(lowerer, node):
    # Other storage types retain their preceding traversal after native checks.
    return (lowerer.schedule.matrix_engine == 'sve' and not lowerer.schedule.streaming_packing
            and lowerer.schedule.packing_order == 'source'
            and node.dtype.value == 'bool'
            and len(node.shape) == 2 and min(node.shape) >= 32
            and not any(value.op in {'matmul', 'batched_matmul'} for value in lowerer.kernel.semantic_nodes))


def _reverse_packing_supported(lowerer, node):
    return (lowerer.schedule.matrix_engine == 'sve' and not lowerer.schedule.streaming_packing
            and lowerer.schedule.packing_order == 'source' and len(node.shape) == 2
            and node.dtype.value in {'f32', 'i32', 'bf16'})


class ArmViewLowerer(Lowerer):
    @diagnose('lowering', argument=1)
    def view(self, node):
        if node in self.materialized:
            raise NotImplementedError('materialized operands require workspace access')
        if node.op == "input":
            return node, tuple(range(len(node.shape)))
        if node.op == "transpose":
            leaf, axes = self.view(node.args[0])
            return leaf, tuple(axes[i] for i in node.attr("axes"))
        if node.op == "index":
            leaf, axes = self.view(node.args[0])
            mapped = [None] * len(node.shape)
            for source_axis, (output_axis, _, _) in enumerate(index_map(node.args[0].shape, node.attr("index"))):
                if output_axis is not None: mapped[output_axis] = axes[source_axis]
            return leaf, tuple(mapped)
        raise NotImplementedError("matrix operands must be input views; schedule materialization is not implemented")

    def binary(self, body, op, a, b, dtype="i64"):
        return self.emit(body, op, dtype, a, b)

    def minimum(self, body, a, b):
        test = self.binary(body, "lt", a, b, "bool")
        return self.emit(body, "select", "i64", test, a, b)

    def view_offset(self, node, indices, body):
        indices = tuple(self.const(body, 0) if dim == 1 else index for dim, index in zip(node.shape, indices))
        if node.op == "index":
            return self.view_offset(node.args[0], self.index_coordinates(node, indices, body), body)
        if node.op == "transpose":
            inverse = [None] * len(indices)
            for logical, physical in enumerate(node.attr("axes")): inverse[physical] = indices[logical]
            return self.view_offset(node.args[0], tuple(inverse), body)
        leaf, axes = self.view(node)
        offset = self.const(body, 0)
        for logical, physical in enumerate(axes):
            index = self.const(body, 0) if node.shape[logical] == 1 else indices[logical]
            stride = self.emit(body, "stride", "i64", slot=self.strides[leaf] + physical)
            offset = self.binary(body, "add", offset, self.binary(body, "mul", index, stride))
        return offset

    def view_stride(self, node, axis, body):
        from .access_analysis import AccessAnalysis
        if not hasattr(self, '_access_analysis'):
            self._access_analysis = AccessAnalysis()
        view = self._access_analysis.view(node)
        if view is None:
            raise NotImplementedError("effective strides require an input view")
        fact = view.axes[axis]
        if fact.constant:
            return self.const(body, 0)
        stride = self.emit(body, 'stride', 'i64', slot=self.strides[view.leaf] + fact.input_axis)
        return stride if fact.multiplier == 1 else self.binary(
            body, 'mul', stride, self.const(body, fact.multiplier))


    def grouped_output_loops(self, rows, columns, im, jn, m, n):
        """Visit cache-sized output regions without splitting the K reduction."""
        bm, bn, _ = self.schedule.tile
        counts = ((m + bm - 1) // bm, (n + bn - 1) // bn)
        sizes = self.schedule.tile_group
        group = [self.value('i64'), self.value('i64')]
        local = [self.value('i64'), self.value('i64')]
        bounds, first, extent = [], [], []
        for axis in range(2):
            first.append(self.binary(bounds, 'mul', group[axis], self.const(bounds, sizes[axis])))
            extent.append(self.minimum(bounds, self.const(bounds, sizes[axis]),
                self.binary(bounds, 'sub', self.const(bounds, counts[axis]), first[axis])))
        bind_m = Instruction('add', result=im, args=(first[0], local[0]))
        bind_n = Instruction('add', result=jn, args=(first[1], local[1]))
        if self.schedule.tile_order == 'column-major':
            inner = [Instruction('for', attrs={'iv': local[0], 'extent': extent[0]},
                                 body=[bind_m] + rows + columns)]
            bounds.append(Instruction('for', attrs={'iv': local[1], 'extent': extent[1]},
                                      body=[bind_n] + inner))
            order = (1, 0)
        else:
            inner = [Instruction('for', attrs={'iv': local[1], 'extent': extent[1]},
                                 body=[bind_n] + columns)]
            bounds.append(Instruction('for', attrs={'iv': local[0], 'extent': extent[0]},
                                      body=[bind_m] + rows + inner))
            order = (0, 1)
        body = bounds
        for axis in reversed(order):
            body = [Instruction('for', attrs={'iv': group[axis],
                'extent': (counts[axis] + sizes[axis] - 1) // sizes[axis]}, body=body)]
        return body


class ArmVectorLowerer(ArmViewLowerer):
    def __init__(self, kernel, schedule, lanes):
        super().__init__(common_subexpressions(kernel), Schedule(math_mode=schedule.math_mode))
        self.schedule = schedule
        if schedule.selection_block:
            from .ordering import validate_selection
            validate_selection(self.kernel, schedule)
        from .region_schedule import configure
        configure(self, self.kernel, schedule)
        self.packed_views = {}
        self.computed_operands = set()
        self.scalar_vectors = {}
        self.prologue = []
        self.workspace_floats = 0
        self.lanes = lanes

    def reserve_workspace(self, size, *, pinned=False):
        self.workspace_bytes = self.workspace_floats * 4
        base = super().reserve_workspace(size, pinned=pinned)
        self.workspace_floats = self.workspace_bytes // 4
        return base

    def validate_fp32(self, target):
        schedule = self.schedule
        if schedule.pair_scale_groups:
            raise ValueError("scale-group pairing requires block-scaled INT8 matmul")
        if schedule.matrix_engine == "sme":
            target.require("sme", "sve", "sve2", "sme-f32f32")
            bits = target.sme_bits
        else:
            target.require("sve")
            bits = target.sve_bits
        if bits is None:
            raise ValueError("Arm lowering requires a verified vector length")
        bm, bn, bk = schedule.tile
        legal_rows = tuple(self.lanes * i for i in range(1, 5)) if schedule.matrix_engine == "sme" else (1, 2, 4, 8, 16)
        from .pointwise_groups import uses_groups
        columns = 8 if uses_groups(self.kernel, schedule, self.lanes) else 4
        if bm not in legal_rows or bn % self.lanes or not 1 <= bn // self.lanes <= columns:
            raise ValueError("Arm FP32 tile requires the engine's row count and 1-4 column vectors")
        if schedule.matrix_engine == 'sme' and (bm // self.lanes) * (bn // self.lanes) > 4:
            raise ValueError('FP32 SME allows at most four ZA tiles')
        if schedule.matrix_engine == "sve" and bm * (bn // self.lanes) > 16:
            raise ValueError("SVE FP32 schedule allows at most 16 accumulator vectors")
        if schedule.matrix_engine == "sve" and bk != 1:
            raise ValueError("SVE FP32 schedule currently consumes one K element per iteration")
        if schedule.threads != 1 or schedule.memory != "caller":
            raise NotImplementedError("Arm multi-thread/memory placement requires the task runtime")
        if len(self.kernel.outputs) != 1 or len(self.kernel.outputs[0].shape) > 2:
            raise NotImplementedError("Arm FP32 lowering currently requires one scalar/vector/matrix output")
        dots = [node for node in self.kernel.nodes if node.op == "matmul"]
        if len(dots) > 1 or (schedule.matrix_engine == "sme" and not dots):
            raise NotImplementedError("SME needs one matrix product; SVE supports zero or one")
        self.dot = dots[0] if dots else None
        self.output = self.kernel.outputs[0]
        if self.output.dtype.value != "f32":
            raise NotImplementedError("Arm vector output must be FP32; bool output storage is not yet implemented")
        if self.dot is not None and self.output.shape != self.dot.shape:
            raise ValueError("Arm epilogue must preserve matrix output shape")
        allowed = {"input", "constant", "transpose", "index", "matmul", "add", "sub", "mul",
                   "div", "fma", "lt", "gt", "le", "ge", "eq", "ne", "select", "sqrt", "abs",
                   'floor', 'ceil', 'trunc', 'round_even'}
        if schedule.matrix_engine == 'sve' and schedule.math_mode == 'strict':
            allowed.update(('exp', 'log', 'tanh', 'sin', 'cos'))
        from .sme_operand_fusion import computed_operand
        computed_nodes = set()
        if self.dot is not None and schedule.matrix_engine == 'sme':
            for operand in self.dot.args:
                if computed_operand(operand):
                    if schedule.math_mode != 'strict' or not self.packing_lanes:
                        raise NotImplementedError('computed SME operands require strict math and a verified SVE length')
                    if schedule.streaming_packing:
                        raise NotImplementedError('computed SME operands use nonstreaming SVE preparation')
                    self.computed_operands.add(operand)
                    from .ir import Kernel
                    computed_nodes.update(Kernel('operand', operand).nodes)
        for node in self.kernel.nodes:
            with diagnostic_scope(node, 'lowering'):
                if node not in computed_nodes and (node.op not in allowed or node.dtype.value not in {"f32", "bool"}):
                    raise NotImplementedError(f"Arm FP32 lowering does not yet support {node.op}/{node.dtype.value}")
                if node.op == "input" and node.dtype.value != "f32" and node not in computed_nodes:
                    raise NotImplementedError("Arm FP32 matrix inputs must have FP32 dtype")
        for operand in self.dot.args if self.dot is not None else ():
            if operand not in self.computed_operands:
                self.view(operand)

    def direct_view(self, node, axis, body):
        if axis < 0 or node.shape[axis] == 1:
            return self.const(body, True, "bool")
        stride = self.view_stride(node, axis, body)
        return self.binary(body, "eq", stride, self.const(body, 1), "bool")

    def direct_read_view(self, node, axis, body):
        return self.direct_view(node, axis, body)

    def packed_offset(self, node, indices, body, base, order, panel):
        if panel and self.schedule._fp32_panel_depth and self.dot is not None and node is self.dot.args[1]:
            from .sme_row_panel import rhs_offset
            return rhs_offset(self, node, indices, body, base, panel)
        offset = self.const(body, 0)
        if panel:
            split = self.binary(body, "idiv", indices[order[-1]], self.const(body, panel))
            offset = split
        for axis in order:
            extent = panel if panel and axis == order[-1] else node.shape[axis]
            offset = self.binary(body, "mul", offset, self.const(body, extent))
            index = self.const(body, 0) if node.shape[axis] == 1 else indices[axis]
            if panel and axis == order[-1]:
                index = self.binary(body, "rem", index, self.const(body, panel))
            offset = self.binary(body, "add", offset, index)
        return self.binary(body, "add", offset, self.workspace_base(body, base * 4, unit=4))

    def register_view(self, node, varying_axis):
        from .bf16_storage import compact, register
        if compact(self, node):
            return register(self, node, varying_axis)
        key = (node, varying_axis)
        if key not in self.packed_views:
            order = tuple(i for i in range(len(node.shape)) if i != varying_axis)
            if varying_axis >= 0:
                order += (varying_axis,)
            panel = self.lanes if len(node.shape) == 2 and varying_axis == 0 else 0
            from .sme_operand_fusion import shifted_rows
            if self.rhs_panel(node, varying_axis) or (
                    varying_axis == 1 and node in self.computed_operands and shifted_rows(node)):
                panel = self.schedule.tile[1]
            size = math.prod(node.shape)
            if panel:
                outer = order[-1]
                size = ((node.shape[outer] + panel - 1) // panel) * panel * node.shape[1 - outer]
            base = self.reserve_workspace(size * 4, pinned=True)
            self.packed_views[key] = (base // 4, order, panel)
        return self.packed_views[key]

    def rhs_panel(self, node, axis):
        return (self.schedule.pack_rhs and self.dot is not None and node is self.dot.args[1]
                and axis == 1 and node.shape[1] > 1)

    def load_view(self, node, indices, varying_axis, predicate, body, *, direct_access=None):
        from .bf16_storage import compact, load
        if compact(self, node):
            return load(self, node, indices, varying_axis, predicate, body)
        if node in self.computed_operands:
            base, order, panel = self.register_view(node, varying_axis)
            offset = self.packed_offset(node, indices, body, base, order, panel)
            return self.emit(body, 'arm_workspace_load', 'vf32', predicate, offset,
                             splat=varying_axis < 0 or node.shape[varying_axis] == 1)
        leaf, _ = self.view(node)
        row_preparation = getattr(self, 'row_input_preparation', None)
        if (row_preparation is not None and direct_access is None and node in row_preparation.bases
                and varying_axis == len(row_preparation.shape)-1):
            return row_preparation.load(node, indices, predicate, body)
        splat = varying_axis < 0 or node.shape[varying_axis] == 1
        if splat and direct_access is not False:
            source_offset = self.view_offset(node, indices, body)
            integer = node.dtype.value in {'i8', 'u8', 'i32', 'bool'}
            # Boolean storage may contain any nonzero byte, not only 0 or 1.
            storage = 'u8' if node.dtype.value == 'bool' else node.dtype.value
            scalar = self.emit(body, 'load', storage, source_offset, input=self.inputs[leaf])
            scalar = self.cast(body, scalar, 'i32' if integer else 'f32')
            value = self.emit(body, 'arm_splat_i32' if integer else 'arm_splat',
                              'vi32' if integer else 'vf32', scalar)
            if node.dtype.value == 'bool':
                value = self.emit(body, 'arm_to_predicate', 'vpred', predicate, value)
            return value
        if (direct_access is None and (node in getattr(self, 'direct_read_views', ())
                or leaf in getattr(self, 'direct_byte_sources', ())
                or (getattr(self, 'pointwise_direct_reads', False) and _direct_pointwise_view(self, node)))):
            source_offset = self.view_offset(node, indices, body)
            if (node, varying_axis) in getattr(self, 'contiguous_fp32_reads', ()):
                return self.emit(body, 'arm_packed_load', 'vf32', predicate, self.const(body, 0),
                                 source_offset, self.const(body, True, 'bool'), input=self.inputs[leaf],
                                 storage='f32', splat=False)
            stride = self.view_stride(node, varying_axis, body)
            lanes = self.emit(body, 'arm_index_i32', 'vi32', self.const(body, 0, 'i32'),
                              self.const(body, 1, 'i32'))
            storage = node.dtype.value
            dtype = 'vpred' if storage == 'bool' else ('vf32' if node.dtype.floating else 'vi32')
            if storage == 'bool':
                fallback = self.emit(body, 'arm_predicate', 'vpred', self.const(body, 0))
            else:
                fallback = self.emit(body, 'arm_splat' if node.dtype.floating else 'arm_splat_i32',
                                     dtype, self.const(body, 0, 'f32' if node.dtype.floating else 'i32'))
            return self.emit(body, 'arm_gather', dtype, predicate, lanes, fallback, stride,
                             source_offset, input=self.inputs[leaf], storage=storage,
                             index_extent=self.lanes, affine_view=True)
        base, order, panel = self.register_view(node, varying_axis)
        offset = self.packed_offset(node, indices, body, base, order, panel)
        source_offset = self.view_offset(node, indices, body)
        if direct_access is None:
            direct = (self.const(body, False, "bool") if self.rhs_panel(node, varying_axis)
                      else self.direct_read_view(node, varying_axis, body))
        else:
            direct = self.const(body, direct_access, "bool")
        integer = node.dtype.value in {"i8", "u8", "i32", "bool"}
        operation = "arm_half_load" if node.dtype.value in {"f16", "bf16"} else ("arm_integer_load" if integer else "arm_packed_load")
        value = self.emit(body, operation,
                         "vi32" if integer else "vf32", predicate, offset, source_offset,
                         direct, splat=splat, input=self.inputs[leaf], storage=node.dtype.value)
        if node.dtype.value == "bool":
            value = self.emit(body, "arm_to_predicate", "vpred", predicate, value)
        from .pointwise_groups import factor_view_base
        value = factor_view_base(self, node, indices, varying_axis, predicate, body, value, direct_access)
        return value

    def packing_rhs(self, node, base, order, panel):
        setup = []
        direct = self.direct_view(node, 1, setup)

        def path(vectorized):
            result = []
            def columns(destination, first, width):
                rows, ki = [], self.value("i64")
                def copy(body, col, vector):
                    offset = self.packed_offset(node, (ki, col), body, base, order, panel)
                    if vector:
                        leaf, _ = self.view(node)
                        source = self.view_offset(node, (ki, col), body)
                        value = self.emit(body, "pack_load4", "v4f32", source, input=self.inputs[leaf])
                    else:
                        value = self.expression(node, (ki, col), body, {})
                    body.append(Instruction("pack_store4" if vector else "pack_store", args=(offset, value)))
                if vectorized:
                    if self.schedule.streaming_packing:
                        leaf, _ = self.view(node)
                        vectors, vi = [], self.value('i64')
                        step = self.binary(vectors, 'mul', vi, self.const(vectors, self.lanes))
                        col = self.binary(vectors, 'add', first, step)
                        extent = self.binary(vectors, 'sub', self.const(vectors, width), step)
                        pg = self.emit(vectors, 'arm_predicate', 'vpred', extent)
                        source = self.binary(vectors, 'mul', self.view_offset(node, (ki, col), vectors),
                                             self.const(vectors, 4))
                        value = self.emit(vectors, 'arm_source_words', 'vi32', pg, source, input=self.inputs[leaf])
                        offset = self.packed_offset(node, (ki, col), vectors, base, order, panel)
                        vectors.append(Instruction('arm_workspace_store_i32', args=(pg, offset, value)))
                        rows.append(Instruction('for', attrs={'iv': vi, 'extent': (width + self.lanes - 1) // self.lanes},
                                                body=vectors))
                        destination.append(Instruction('for', attrs={'iv': ki, 'extent': node.shape[0]}, body=rows))
                        return
                    if width // 4:
                        vectors, vi = [], self.value("i64")
                        col = self.binary(vectors, "add", first,
                                          self.binary(vectors, "mul", vi, self.const(vectors, 4)))
                        copy(vectors, col, True)
                        rows.append(Instruction("for", attrs={"iv": vi, "extent": width // 4}, body=vectors))
                    for tail in range(width // 4 * 4, width):
                        copy(rows, self.binary(rows, "add", first, self.const(rows, tail)), False)
                else:
                    values, ci = [], self.value("i64")
                    copy(values, self.binary(values, "add", first, ci), False)
                    rows.append(Instruction("for", attrs={"iv": ci, "extent": width}, body=values))
                destination.append(Instruction("for", attrs={"iv": ki, "extent": node.shape[0]}, body=rows))
            if node.shape[1] // panel:
                panels, pi = [], self.value("i64")
                first = self.binary(panels, "mul", pi, self.const(panels, panel))
                columns(panels, first, panel)
                result.append(Instruction("for", attrs={"iv": pi, "extent": node.shape[1] // panel}, body=panels))
            if node.shape[1] % panel:
                columns(result, self.const(result, node.shape[1] // panel * panel), node.shape[1] % panel)
            return result

        setup.append(Instruction("if", args=(direct,), body=path(True)))
        indirect = self.binary(setup, "eq", direct, self.const(setup, False, "bool"), "bool")
        setup.append(Instruction("if", args=(indirect,), body=path(False)))
        return setup

    def record_preparation(self, node, base, start, stop, layout):
        from .preparation import PreparationRegion
        self.preparations.append(PreparationRegion(node, base,
            self.workspace_buffers[base]['size'], start, stop, tuple(sorted(layout.items()))))

    def packing(self, setup_offset=0):
        setup = []
        for (node, axis), (base, order, panel) in self.packed_views.items():
            count = math.prod(node.shape)
            if node in self.computed_operands:
                if not count:
                    continue
                from .sme_operand_fusion import pack_expression
                from .bf16_storage import compact
                narrow = compact(self, node)
                if narrow:
                    from .bf16_copy import linear_pack as pack_expression
                start = setup_offset + len(setup)
                setup.extend(pack_expression(self, node, axis, base, order, panel))
                self.record_preparation(node, base * 4, start, setup_offset + len(setup),
                    dict(kind='computed-vector', shape=node.shape, storage='bf16' if narrow else 'f32', axis=axis,
                         order=order, panel=panel, conditional=False,
                         **({'exact_widen_on_load': True} if narrow else {})))
                continue
            if not count or axis < 0 or node.shape[axis] == 1:
                continue
            start = setup_offset + len(setup)
            layout = dict(kind='vector-view', shape=node.shape, storage=node.dtype.value,
                          axis=axis, order=order, panel=panel,
                          conditional=not self.rhs_panel(node, axis))
            if self.rhs_panel(node, axis):
                if self.schedule._fp32_panel_depth:
                    layout['reduction_panel_depth'] = self.schedule._fp32_panel_depth
                packed = self.packing_rhs(node, base, order, panel)
                if self.schedule.za_pack and node.dtype.value == 'f32':
                    from .sme_za_pack import fp32_view
                    packed = fp32_view(self, node, axis, base, order, panel, packed)
                setup.extend(packed)
                self.record_preparation(node, base * 4, start, setup_offset + len(setup), layout)
                continue
            # Blocking keeps source and destination cache lines live together
            # during transposition, including power-of-two leading dimensions.
            _, axes = self.view(node)
            traversal = tuple(sorted(range(len(node.shape)), key=lambda i: -1 if axes[i] is None else axes[i]))
            indices = [None] * len(node.shape)

            def element(body):
                position = self.packed_offset(node, indices, body, base, order, panel)
                value = self.expression(node, tuple(indices), body, {})
                if node.dtype.value in {"i8", "u8", "i32", "bool"}:
                    value = self.cast(body, value, "i32")
                elif node.dtype.value in {"f16", "bf16"}:
                    value = self.cast(body, value, "f32")
                body.append(Instruction("pack_store", args=(position, value)))

            def lanes(body, dim, starts, extents):
                if dim == len(traversal):
                    element(body)
                    return
                logical = traversal[dim]
                nested, iv = [], self.value("i64")
                indices[logical] = self.binary(nested, "add", starts[logical], iv)
                lanes(nested, dim + 1, starts, extents)
                body.append(Instruction("for", attrs={"iv": iv, "extent": extents[logical]}, body=nested))

            def vector_tile(body, starts, reversed_source=False):
                fast = 1 - axis
                vectors = []
                leaf, _ = self.view(node)
                dtype = 'v4f32' if node.dtype.floating else 'v4i32'
                storage = {} if node.dtype.value == 'f32' else {'storage': node.dtype.value}
                for lane in range(4):
                    idx = [starts[i] for i in range(2)]
                    idx[axis] = self.binary(body, "add", idx[axis], self.const(body, lane))
                    if reversed_source:
                        idx[fast] = self.binary(body, 'add', idx[fast], self.const(body, 3))
                    offset = self.view_offset(node, idx, body)
                    value = self.emit(body, "pack_load4", dtype, offset, input=self.inputs[leaf], **storage)
                    vectors.append(value)
                def shuffle(a, b, mask):
                    return self.emit(body, "shuffle4", dtype, a, b, mask=mask)
                t0 = shuffle(vectors[0], vectors[1], (0, 4, 1, 5))
                t1 = shuffle(vectors[0], vectors[1], (2, 6, 3, 7))
                t2 = shuffle(vectors[2], vectors[3], (0, 4, 1, 5))
                t3 = shuffle(vectors[2], vectors[3], (2, 6, 3, 7))
                columns = (shuffle(t0, t2, (0, 1, 4, 5)), shuffle(t0, t2, (2, 3, 6, 7)),
                           shuffle(t1, t3, (0, 1, 4, 5)), shuffle(t1, t3, (2, 3, 6, 7)))
                if reversed_source:
                    columns = columns[::-1]
                for lane, vector in enumerate(columns):
                    col = self.binary(body, "add", starts[fast], self.const(body, lane))
                    idx = [starts[i] for i in range(2)]
                    idx[fast] = col
                    offset = self.packed_offset(node, idx, body, base, order, panel)
                    body.append(Instruction("pack_store4", args=(offset, vector)))

            def blocks(body, dim, starts, extents, reversed_source=False):
                if dim == len(traversal):
                    if len(traversal) != 2 or not _vector_packing_supported(self, node) or self.schedule.streaming_packing:
                        lanes(body, 0, starts, extents)
                        return
                    contiguous = (self.const(body, True, 'bool') if reversed_source else
                                  self.direct_view(node, 1 - axis, body))
                    full = contiguous
                    for logical in range(2):
                        valid = self.binary(body, "eq", extents[logical], self.const(body, 4), "bool")
                        full = self.binary(body, "and", full, valid, "bool")
                    vector_body, scalar_body = [], []
                    vector_tile(vector_body, starts, reversed_source)
                    lanes(scalar_body, 0, starts, extents)
                    body.append(Instruction("if", args=(full,), body=vector_body))
                    other = self.binary(body, "eq", full, self.const(body, False, "bool"), "bool")
                    body.append(Instruction("if", args=(other,), body=scalar_body))
                    return
                logical = traversal[dim]
                size = node.shape[logical]
                nested, iv = [], self.value("i64")
                start = self.binary(nested, "mul", iv, self.const(nested, 4))
                extent = self.minimum(nested, self.const(nested, 4),
                                      self.binary(nested, "sub", self.const(nested, size), start))
                blocks(nested, dim + 1, {**starts, logical: start}, {**extents, logical: extent}, reversed_source)
                body.append(Instruction("for", attrs={"iv": iv, "extent": (size + 3) // 4}, body=nested))
            direct = self.direct_read_view(node, axis, setup)
            needs_pack = self.binary(setup, "eq", direct, self.const(setup, False, "bool"), "bool")
            packed_body = []
            if self.schedule.packing_order == "panel-split" and panel and node.dtype.value == "f32":
                # Separate full panels, four-element tiles and tails at lowering
                # time so the regular path has no dynamic min/ceil bounds.
                def row_panel(body, first_row, height):
                    def reduction_tile(destination, col, width):
                        if height // 4:
                            tile_body, sub = [], self.value("i64")
                            row = self.binary(tile_body, "add", first_row,
                                              self.binary(tile_body, "mul", sub, self.const(tile_body, 4)))
                            blocks(tile_body, len(traversal), {0: row, 1: col},
                                   {0: self.const(tile_body, 4), 1: self.const(tile_body, width)})
                            destination.append(Instruction("for", attrs={"iv": sub, "extent": height // 4}, body=tile_body))
                        if height % 4:
                            row = self.binary(destination, "add", first_row, self.const(destination, height // 4 * 4))
                            lanes(destination, 0, {0: row, 1: col},
                                  {0: self.const(destination, height % 4), 1: self.const(destination, width)})
                    if node.shape[1] // 4:
                        reduction, ki = [], self.value("i64")
                        col = self.binary(reduction, "mul", ki, self.const(reduction, 4))
                        reduction_tile(reduction, col, 4)
                        body.append(Instruction("for", attrs={"iv": ki, "extent": node.shape[1] // 4}, body=reduction))
                    if node.shape[1] % 4:
                        reduction_tile(body, self.const(body, node.shape[1] // 4 * 4), node.shape[1] % 4)
                if node.shape[0] // panel:
                    panels, pi = [], self.value("i64")
                    row = self.binary(panels, "mul", pi, self.const(panels, panel))
                    row_panel(panels, row, panel)
                    packed_body.append(Instruction("for", attrs={"iv": pi, "extent": node.shape[0] // panel}, body=panels))
                if node.shape[0] % panel:
                    row_panel(packed_body, self.const(packed_body, node.shape[0] // panel * panel), node.shape[0] % panel)
            elif self.schedule.packing_order == "panel" and panel and node.dtype.value == "f32":
                # Fill each destination panel before advancing to the next K tile.
                # The same 4x4 transpose and scalar tails preserve the packed ABI.
                pi, kj, sub = self.value("i64"), self.value("i64"), self.value("i64")
                panels, reduction, subrows = [], [], []
                row = self.binary(panels, "mul", pi, self.const(panels, panel))
                rows = self.minimum(panels, self.const(panels, panel),
                                    self.binary(panels, "sub", self.const(panels, node.shape[0]), row))
                groups = self.binary(panels, "idiv", self.binary(panels, "add", rows, self.const(panels, 3)),
                                     self.const(panels, 4))
                col = self.binary(reduction, "mul", kj, self.const(reduction, 4))
                cols = self.minimum(reduction, self.const(reduction, 4),
                                    self.binary(reduction, "sub", self.const(reduction, node.shape[1]), col))
                offset = self.binary(subrows, "mul", sub, self.const(subrows, 4))
                first = self.binary(subrows, "add", row, offset)
                count = self.minimum(subrows, self.const(subrows, 4),
                                     self.binary(subrows, "sub", rows, offset))
                blocks(subrows, len(traversal), {0: first, 1: col}, {0: count, 1: cols})
                reduction.append(Instruction("for", attrs={"iv": sub, "extent": groups}, body=subrows))
                panels.append(Instruction("for", attrs={"iv": kj, "extent": (node.shape[1] + 3) // 4}, body=reduction))
                packed_body.append(Instruction("for", attrs={"iv": pi, "extent": (node.shape[0] + panel - 1) // panel}, body=panels))
            elif _reverse_packing_supported(self, node):
                def traversal_body(reversed_source):
                    body = []
                    blocks(body, 0, {}, {}, reversed_source)
                    return body
                stride = self.view_stride(node, 1 - axis, packed_body)
                reversed_source = self.binary(packed_body, 'eq', stride, self.const(packed_body, -1), 'bool')
                packed_body.append(Instruction('if', args=(reversed_source,), body=traversal_body(True)))
                ordinary = self.binary(packed_body, 'eq', reversed_source, self.const(packed_body, False, 'bool'), 'bool')
                packed_body.append(Instruction('if', args=(ordinary,), body=traversal_body(False)))
            elif _cache_packing_supported(self, node):
                from .packing_tiles import cache_tiles
                cache_tiles(self, node.shape, traversal, packed_body,
                            lambda destination, starts, extents:
                            blocks(destination, len(traversal), starts, extents))
            else:
                blocks(packed_body, 0, {}, {})
            if (self.schedule.za_pack and node.dtype.value == 'f32' and
                    self.dot is not None and node in self.dot.args and len(node.shape) == 2):
                from .sme_za_pack import fp32_view
                packed_body = fp32_view(self, node, axis, base, order, panel, packed_body)
            setup.append(Instruction("if", args=(needs_pack,), body=packed_body))
            self.record_preparation(node, base * 4, start, setup_offset + len(setup), layout)
        return setup

    def outline_output_tile(self, rows, columns, im, jn):
        if not self.schedule.outline_tiles:
            return rows, columns
        body = self.prologue + rows + columns
        self.prologue = []
        return [], [Instruction('arm_tile', args=(im, jn), body=body)]

    def za_row(self, body, predicate, row, tile, *, integer=False):
        # Keep the qualified merge: undef coalesced LX2 exports onto one register.
        return self.emit(body, 'arm_za_read_i32' if integer else 'arm_za_read',
                         'vi32' if integer else 'vf32', predicate, row,
                         tile=tile)

    def za_output_loop(self, row, count, body):
        # Fully unrolled exports keep many row addresses live across the K loop.
        return Instruction('for', attrs={'iv': row, 'extent': count, 'unroll': False}, body=body)

    def epilogue(self, node, row, col, predicate, accumulator, body, cache, *, vector_axis=1):
        if node in cache:
            return cache[node]
        if (node is self.output and self.dot is None
                and self.schedule.math_mode == 'fast' and self.schedule.matrix_engine == 'sve'):
            from .pointwise_fma import operands
            fused = operands(self.kernel)
            if fused is not None:
                args = [self.epilogue(arg, row, col, predicate, accumulator, body, cache,
                                      vector_axis=vector_axis) for arg in fused]
                value = self.emit(body, 'arm_fma', 'vf32', predicate, args[2], args[0], args[1])
                cache[node] = value
                return value
        if self.schedule.math_mode == 'fast' and self.schedule.matrix_engine == 'sve':
            from .sve_root_math import root_kind, root_input, root_f32
            kind = root_kind(node)
            if kind is not None:
                source = self.epilogue(root_input(node), row, col, predicate, accumulator,
                                       body, cache, vector_axis=vector_axis)
                value = root_f32(self, predicate, source, body, kind)
                cache[node] = value
                return value
        if node is self.dot:
            value = accumulator
        elif node.op == "constant":
            scalar = self.const(body, node.attr("value"), "f32")
            value = self.emit(body, "arm_splat", "vf32", scalar)
        elif node.op in {"input", "transpose", "index"}:
            if math.prod(node.shape) == 1:
                if node not in self.scalar_vectors:
                    indices = tuple(self.const(self.prologue, 0) for _ in node.shape)
                    scalar = self.expression(node, indices, self.prologue, {})
                    self.scalar_vectors[node] = self.emit(self.prologue, "arm_splat", "vf32", scalar)
                value = self.scalar_vectors[node]
                cache[node] = value
                return value
            elif len(node.shape) == 1:
                indices, axis = (col,), 0 if vector_axis == 1 else -1
            else:
                indices, axis = (row, col), vector_axis
            if vector_axis == 0 and axis >= 0 and node.shape[axis] != 1:
                # The column branch proves this view contiguous before entry.
                # Do not register another packing allocation for the epilogue.
                leaf, _ = self.view(node)
                offset = self.binary(body, 'mul', self.view_offset(node, indices, body), self.const(body, 4))
                words = self.emit(body, 'arm_source_words', 'vi32', predicate, offset, input=self.inputs[leaf])
                value = self.emit(body, 'arm_reinterpret_f32', 'vf32', words)
            else:
                value = self.load_view(node, indices, axis, predicate, body)
        else:
            args = [self.epilogue(arg, row, col, predicate, accumulator, body, cache, vector_axis=vector_axis)
                    for arg in node.args]
            dtype = "vpred" if node.dtype.value == "bool" else "vf32"
            if node.op == 'exp':
                from .sve_math import exp_f32
                if dict(node.attrs).get('approximation') is not None:
                    from .approximate_exp import lower
                    value = lower(self, predicate, args[0], body, node.attr('approximation'))
                else:
                    value = exp_f32(self, predicate, args[0], body)
            elif node.op == 'log':
                from .sve_math import log_f32
                value = log_f32(self, predicate, args[0], body)
            elif node.op == 'tanh':
                from .sve_math import tanh_f32
                value = tanh_f32(self, predicate, args[0], body)
            elif node.op == 'fma':
                value = self.emit(body, 'arm_fma', 'vf32', predicate, args[2], args[0], args[1],
                                  streaming=self.schedule.matrix_engine == 'sme')
            elif node.op in {'floor', 'ceil', 'trunc', 'round_even'}:
                value = self.emit(body, 'arm_' + node.op, 'vf32', predicate, args[0],
                                  streaming=self.schedule.matrix_engine == 'sme')
            elif node.op in {'sin', 'cos'}:
                from .sve_trigonometry import trig_f32
                value = trig_f32(self, predicate, args[0], body, node.op)
            else:
                value = self.emit(body, "arm_" + node.op, dtype, predicate, *args)
        cache[node] = value
        return value

class ArmFP32Lowerer(ArmVectorLowerer):
    def __init__(self, kernel, schedule, target):
        bits = target.sme_bits if schedule.matrix_engine == "sme" else target.sve_bits
        if bits is None:
            raise ValueError("Arm lowering requires a verified vector length")
        super().__init__(kernel, schedule, bits // 32)
        self.packing_target = target
        self.packing_lanes = target.sve_bits // 32 if target.sve_bits else None
        self.validate_fp32(target)


class SMELowerer(ArmFP32Lowerer):
    export_transposed = False

    def column_output_guards(self):
        from .sme_column_output import column_epilogue_views
        views = (column_epilogue_views(self.kernel.outputs[0], self.dot)
                 if self.schedule.output_layout == 'strided' and len(self.kernel.outputs) == 1 else None)
        if views is None:
            return None
        # Unit row strides permit contiguous ZA column stores and epilogue reads.
        stride = self.emit(self.prologue, 'stride', 'i64', slot=self.stride_count)
        vertical = self.binary(self.prologue, 'eq', stride, self.const(self.prologue, 1), 'bool')
        for view in views:
            if len(view.shape) == 2 and view.shape[0] > 1:
                direct = self.direct_view(view, 0, self.prologue)
                vertical = self.binary(self.prologue, 'and', vertical, direct, 'bool')
        return vertical, self.emit(self.prologue, 'logical_not', 'bool', vertical)

    def output_columns(self, body, mi, pm, tile_info):
        n = self.dot.shape[1]
        for tile, col, valid, _ in tile_info:
            tile_body, stores = [], []
            column = self.value('i64')
            count = self.minimum(tile_body, self.const(tile_body, self.lanes),
                                 self.binary(tile_body, 'sub', self.const(tile_body, n), col))
            logical_col = self.binary(stores, 'add', col, column)
            value = self.emit(stores, 'arm_za_read_vertical_f32', 'vf32', pm, column, tile=tile)
            if self.export_transposed:
                result = value
                base = self.binary(stores, 'mul', logical_col, self.const(stores, self.dot.shape[0]))
                offset = self.binary(stores, 'add', base, mi)
                axis = len(self.kernel.outputs[0].shape) - 1
            else:
                result = self.epilogue(self.kernel.outputs[0], mi, logical_col, pm, value, stores, {}, vector_axis=0)
                offset = self.binary(stores, 'add', self.binary(stores, 'mul', mi, self.const(stores, n)), logical_col)
                axis = 0
            stores.append(Instruction('arm_store', args=(pm, offset, result),
                                      attrs={'output': 0, 'vector_axis': axis}))
            tile_body.append(self.za_output_loop(column, count, stores))
            body.append(Instruction('if', args=(valid,), body=tile_body))

    def output_row(self, body, row, ri, tile_info):
        n = self.dot.shape[1]
        for tile, col, valid, pn in tile_info:
            tile_body = []
            value = self.za_row(tile_body, pn, ri, tile)
            result = self.epilogue(self.output, row, col, pn, value, tile_body, {})
            offset = self.binary(tile_body, "add", self.binary(tile_body, "mul", row, self.const(tile_body, n)), col)
            tile_body.append(Instruction("arm_store", args=(pn, offset, result), attrs={"output": 0}))
            body.append(Instruction("if", args=(valid,), body=tile_body))

    def lower(self):
        if self.schedule._fp32_panel_depth:
            from .sme_row_panel import lower
            return lower(self)
        if getattr(self, 'banked_column_exports', False):
            from .column_banks import lower
            return lower(self)
        if self.schedule._hybrid_fp32:
            from .sme_hybrid import lower
            return lower(self)
        if (self.export_transposed or self.schedule.tile[0] != self.lanes or self.schedule.reduction_unroll != 1
                or self.schedule.k_pipeline):
            from .sme_fp32_grid import lower_grid
            return lower_grid(self)
        m, n = self.dot.shape
        if m == 0 or n == 0:
            return self.make_program([], workspace_bytes=0)
        k = self.dot.args[0].shape[1]
        bm, bn, bk = self.schedule.tile
        tiles = bn // self.lanes
        body, rows, columns = [], [], []
        im, jn = self.value("i64"), self.value("i64")
        mi = self.binary(rows, "mul", im, self.const(rows, bm))
        row_count = self.minimum(rows, self.const(rows, bm),
                                 self.binary(rows, "sub", self.const(rows, m), mi))
        pm = self.emit(rows, "arm_predicate", "vpred", row_count)
        nj = self.binary(columns, "mul", jn, self.const(columns, bn))
        columns.append(Instruction("arm_za_zero"))
        tile_info = []
        for tile in range(tiles):
            col = self.binary(columns, "add", nj, self.const(columns, tile * self.lanes))
            valid = self.binary(columns, "lt", col, self.const(columns, n), "bool")
            # Signed whilelt produces all-false when a final tile is beyond N.
            remaining = self.binary(columns, "sub", self.const(columns, n), col)
            pn = self.emit(columns, "arm_predicate", "vpred", remaining)
            tile_info.append((tile, col, valid, pn))
        groups, inner = [], []
        kg, ki = self.value("i64"), self.value("i64")
        k0 = self.binary(groups, "mul", kg, self.const(groups, bk))
        extent = self.minimum(groups, self.const(groups, bk),
                              self.binary(groups, "sub", self.const(groups, k), k0))
        kk = self.binary(inner, "add", k0, ki)
        av = self.load_view(self.dot.args[0], (mi, kk), 0, pm, inner)
        for tile, col, valid, pn in tile_info:
            contribution = []
            bv = self.load_view(self.dot.args[1], (kk, col), 1, pn, contribution)
            contribution.append(Instruction("arm_mopa", args=(pm, pn, av, bv), attrs={"tile": tile}))
            inner.append(Instruction("if", args=(valid,), body=contribution))
        groups.append(Instruction("for", attrs={"iv": ki, "extent": extent}, body=inner))
        columns.append(Instruction("for", attrs={"iv": kg, "extent": (k + bk - 1) // bk}, body=groups))
        result_rows = []
        ri = self.value("i64")
        row = self.binary(result_rows, "add", mi, ri)
        self.output_row(result_rows, row, ri, tile_info)
        ordinary_output = [self.za_output_loop(ri, row_count, result_rows)]
        guards = self.column_output_guards()
        if guards is not None:
            vertical, horizontal = guards
            column_output = []
            self.output_columns(column_output, mi, pm, tile_info)
            columns.extend((Instruction('if', args=(vertical,), body=column_output),
                            Instruction('if', args=(horizontal,), body=ordinary_output)))
        else:
            columns.extend(ordinary_output)
        rows, columns = self.outline_output_tile(rows, columns, im, jn)
        if self.schedule.tile_group:
            body = self.grouped_output_loops(rows, columns, im, jn, m, n)
        elif self.schedule.tile_order == "column-major":
            # Interchange independent output tiles, not the reduction within a tile.
            rows.extend(columns)
            column = [Instruction("for", attrs={"iv": im, "extent": (m + bm - 1) // bm}, body=rows)]
            body.append(Instruction("for", attrs={"iv": jn, "extent": (n + bn - 1) // bn}, body=column))
        else:
            rows.append(Instruction("for", attrs={"iv": jn, "extent": (n + bn - 1) // bn}, body=columns))
            body.append(Instruction("for", attrs={"iv": im, "extent": (m + bm - 1) // bm}, body=rows))
        return self.make_program(self.prologue + body, self.packing())


@diagnose('lowering')
def lower_sme(kernel, schedule, target, *, block_plan=None, automatic=False):
    from .window_input import transpose_schedule, lower_transpose_runs
    if schedule == transpose_schedule(kernel, target):
        return lower_transpose_runs(kernel, schedule, target)
    from .sme_converted_panel import lower as converted_panel, schedule_for
    if schedule.matrix_engine == 'sme' and schedule == schedule_for(kernel, target):
        return converted_panel(kernel, schedule, target)
    from .packed_pairs_product import lower as lower_packed_product
    panel = lower_packed_product(kernel, schedule, target)
    if panel is not None:
        return panel
    if schedule.matrix_engine != "sme":
        raise ValueError("SME lowering requires an SME schedule")
    if len(kernel.outputs) == 1 and kernel.outputs[0].op in {'add', 'sub', 'mul'} and not any(
            n.op in {'matmul', 'batched_matmul', 'block_scaled_matmul'} for n in kernel.nodes) and all(
            n.dtype.value == 'f64' for n in kernel.nodes):
        from .weighted_neighborhood import WeightedNeighborhoodLowerer
        return WeightedNeighborhoodLowerer(kernel, schedule, target).lower()
    if any(node.op in ('matmul', 'batched_matmul') and node.args[0].dtype.value == 'f64'
           for node in kernel.nodes):
        from .sme_fp64 import FP64SMELowerer
        return FP64SMELowerer(kernel, schedule, target).lower()
    from .sme_matvec import matches as matvec_matches, lower_matvec
    if matvec_matches(kernel, schedule, target):
        return lower_matvec(kernel, schedule, target)
    from .sme_materialize import is_transpose, lower_transpose
    if is_transpose(kernel):
        return lower_transpose(kernel, schedule, target)
    from .region_sme import has_region_products, lower_region_sme
    from .contraction_panels import row_product_chain, supports_panel_precision
    if has_region_products(kernel):
        return lower_region_sme(kernel, schedule, target, block_plan=block_plan, automatic=automatic)
    if (schedule.workspace_reuse and math.prod(kernel.outputs[0].shape[:-2]) == 1
            and all(n.args[0].dtype.value in {'f32', 'bf16', 'f16', 'i8'} for n in kernel.nodes
                    if n.op in {'matmul', 'batched_matmul'}) and row_product_chain(kernel)):
        try:
            if schedule.bf16_mode == 'strict' and schedule.math_mode == 'strict':
                from .sme_operand_fusion import widen_bfloat_product
                widened = widen_bfloat_product(kernel, row_chain=True)
                if widened is not kernel:
                    from dataclasses import replace
                    program = lower_region_sme(widened, schedule, target, automatic=automatic)
                    return replace(program, kernel=kernel)
            return lower_region_sme(kernel, schedule, target, block_plan=block_plan, automatic=automatic)
        except NotImplementedError:
            pass
    if any(node.op == 'batched_matmul' for node in kernel.nodes):
        from .sme_batch import lower_sme_batch
        return lower_sme_batch(kernel, schedule, target)
    if schedule.bf16_mode == 'strict' and schedule.math_mode == 'strict':
        from dataclasses import replace
        from .sme_operand_fusion import widen_bfloat_product
        original = common_subexpressions(kernel)
        widened = widen_bfloat_product(original)
        if widened is not original:
            # Keep the external graph identity used by shared packing and bundles.
            return replace(lower_sme(widened, schedule, target), kernel=original)
    if schedule.za_export_rows != 1 and (any(node.op == 'block_scaled_matmul' for node in kernel.nodes) or
            not any(node.op == 'matmul' and node.args[0].dtype.value in ('i8', 'f16', 'bf16')
                    for node in kernel.nodes)):
        raise NotImplementedError('za_export_rows requires raw INT8, FP16 or BF16 SME matmul')
    if schedule.streaming_packing and not any(node.op == 'matmul' and node.args[0].dtype.value == 'f32'
                                             for node in kernel.nodes):
        raise NotImplementedError('streaming_packing requires raw FP32 SME matmul')
    if schedule.k_pipeline and not any(node.op in ('matmul', 'block_scaled_matmul') and
            node.args[0].dtype.value in ('i8', 'f16', 'bf16', 'f32') for node in kernel.nodes):
        raise NotImplementedError('k_pipeline requires INT8, FP16, BF16 or FP32 SME matmul')
    if schedule.za_pack and not any(node.op == 'matmul' and node.args[0].dtype.value in ('f16', 'bf16', 'f32')
                                   for node in kernel.nodes):
        raise NotImplementedError('za_pack requires raw FP16, BF16 or FP32 SME matmul')
    if schedule.direct_rhs and not any(node.op == 'matmul' and node.args[0].dtype.value in ('f16', 'bf16')
                                       for node in kernel.nodes):
        raise NotImplementedError('direct_rhs requires raw FP16 or BF16 SME matmul')
    if schedule.panel_columns and not any(node.op in ('matmul', 'block_scaled_matmul') and
            node.args[0].dtype.value in ('i8', 'f16', 'bf16') for node in kernel.nodes):
        raise NotImplementedError('panel_columns requires packed INT8, FP16 or BF16 SME matmul')
    if schedule.panel_rows and not any(node.op == 'matmul' and
            node.args[0].dtype.value in ('i8', 'f16', 'bf16') for node in kernel.nodes):
        raise NotImplementedError('panel_rows requires raw INT8, FP16 or BF16 SME matmul')
    if schedule.cache_block and not any(node.op == 'matmul' and node.args[0].dtype.value in ('i8', 'f16', 'bf16')
                                        for node in kernel.nodes):
        raise NotImplementedError('cache_block requires raw INT8, FP16 or BF16 SME matmul')
    if schedule.packed_layout != 'panel-major' and not any(
            node.op in ('matmul', 'block_scaled_matmul') and node.args[0].dtype.value in ('i8', 'f16', 'bf16')
            for node in kernel.nodes):
        raise NotImplementedError('tile-interleaved packed_layout requires INT8, FP16 or BF16 SME matmul')
    if schedule.reduction_unroll != 1 and (
            (not schedule.k_pipeline and any(node.op == 'block_scaled_matmul' for node in kernel.nodes)) or
            not any(node.op in ('matmul', 'block_scaled_matmul') and node.args[0].dtype.value in ('i8', 'f16', 'bf16', 'f32')
                    for node in kernel.nodes)):
        raise NotImplementedError('reduction_unroll requires raw SME matmul or a block-scaled K pipeline')
    bfloat = any(node.op == 'matmul' and node.args[0].dtype.value == 'bf16' for node in kernel.nodes)
    row_epilogue = len(kernel.outputs) > 1 or any(node.op in ('sum', 'max', 'min') for node in kernel.nodes)
    def packed(lowerer, row_lowerer):
        if not row_epilogue:
            try:
                ordinary = lowerer(kernel, schedule, target)
            except NotImplementedError:
                # A single consumer can use the same register-local epilogue
                # as a multi-output region, without an intermediate matrix.
                pass
            else:
                return ordinary.lower()
        return row_lowerer(kernel, schedule, target).lower()

    if schedule.bf16_mode != 'strict' and not bfloat:
        raise ValueError('sme-standard numerics require a BF16 matrix product')
    if bfloat:
        from .sme_row import SMEBFloat16RowLowerer
        from .sme_integer import SMEBFloat16Lowerer
        return packed(SMEBFloat16Lowerer, SMEBFloat16RowLowerer)
    if any(node.op == "block_scaled_matmul" for node in kernel.nodes):
        from .sme_block_scaled import SMEBlockScaledLowerer
        return SMEBlockScaledLowerer(kernel, schedule, target).lower()
    if any(node.op == "matmul" and node.args[0].dtype.value == "i8" for node in kernel.nodes):
        from .sme_row import SMEInt8RowLowerer
        from .sme_integer import SMEInt8Lowerer
        return packed(SMEInt8Lowerer, SMEInt8RowLowerer)
    if any(node.op == 'matmul' and node.args[0].dtype.value == 'f16' for node in kernel.nodes):
        from .sme_row import SMEFloat16RowLowerer
        from .sme_integer import SMEFloat16Lowerer
        return packed(SMEFloat16Lowerer, SMEFloat16RowLowerer)
    if row_epilogue:
        from .sme_row import SMERowLowerer
        return SMERowLowerer(kernel, schedule, target).lower()
    if (len(kernel.outputs) == 1 and kernel.outputs[0].op in ('transpose', 'reshape')
            and target.sme_bits and not (schedule._fp32_panel_depth or schedule._hybrid_fp32)):
        from .sme_column_output import linear_epilogue, transposed_product
        from .ir import Kernel
        canonical = common_subexpressions(kernel)
        output = canonical.outputs[0]
        product = transposed_product(output) if output.op == 'transpose' else None
        if product is not None:
            driver = SMELowerer(Kernel(kernel.name, product), schedule, target)
            if driver.kernel.inputs != canonical.inputs:
                raise NotImplementedError('column output must preserve the product input order')
            driver.kernel = canonical
            driver.export_transposed = True
            return driver.lower()
        flat = linear_epilogue(canonical, target.sme_bits // 32, schedule.output_layout)
        if flat is not None:
            driver = SMELowerer(flat, schedule, target)
            if driver.kernel.inputs == canonical.inputs:
                driver.kernel = canonical
                return driver.lower()
    return SMELowerer(kernel, schedule, target).lower()


class SVELowerer(ArmFP32Lowerer):
    def lower(self):
        if self.schedule.vector_loop != 'masked':
            return self.lower_split()
        return self.lower_masked()

    def lower_split(self):
        m,n = self.dot.shape
        if not m or not n:
            return self.make_program([], workspace_bytes=0)
        k = self.dot.args[0].shape[1]
        bm,bn,_ = self.schedule.tile
        predicates = {}

        def tile(body, row_start, col_start, height, width):
            reduction,kk = [],self.value('i64')
            columns = []
            for offset in range(0,width,self.lanes):
                active = min(self.lanes,width-offset)
                if active not in predicates:
                    if active == self.lanes and self.schedule.vector_loop == 'split-full':
                        predicates[active] = self.emit(self.prologue,'arm_full_predicate','vpred')
                    else:
                        predicates[active] = self.emit(self.prologue,'arm_predicate','vpred',self.const(self.prologue,active))
                col = self.binary(body,'add',col_start,self.const(body,offset))
                columns.append((col,predicates[active]))
            bv = [self.load_view(self.dot.args[1],(kk,col),1,predicate,reduction) for col,predicate in columns]
            accumulators,updates,results = [],[],[]
            locations = []
            for offset in range(height):
                row = self.binary(body,'add',row_start,self.const(body,offset))
                scalar = self.expression(self.dot.args[0],(row,kk),reduction,{})
                av = self.emit(reduction,'arm_splat','vf32',scalar)
                for (col,predicate),value in zip(columns,bv):
                    accumulator,result = self.value('vf32'),self.value('vf32')
                    updates.append(self.emit(reduction,'arm_fma','vf32',predicate,accumulator,av,value))
                    accumulators.append(accumulator); results.append(result)
                    locations.append((row,col,predicate,result))
            body.append(Instruction('reduce_group',args=tuple(updates),attrs={'iv':kk,'extent':k,
                                    'accs':tuple(accumulators),'results':tuple(results)},body=reduction))
            for row,col,predicate,result in locations:
                value = self.epilogue(self.output,row,col,predicate,result,body,{})
                offset = self.binary(body,'add',self.binary(body,'mul',row,self.const(body,n)),col)
                body.append(Instruction('arm_store',args=(predicate,offset,value),attrs={'output':0}))

        def column_groups(body,row,height):
            if n//bn:
                columns,iv = [],self.value('i64')
                col = self.binary(columns,'mul',iv,self.const(columns,bn))
                tile(columns,row,col,height,bn)
                body.append(Instruction('for',attrs={'iv':iv,'extent':n//bn},body=columns))
            if n%bn:
                tile(body,row,self.const(body,n//bn*bn),height,n%bn)

        body = []
        if m//bm:
            rows,iv = [],self.value('i64')
            row = self.binary(rows,'mul',iv,self.const(rows,bm))
            column_groups(rows,row,bm)
            body.append(Instruction('for',attrs={'iv':iv,'extent':m//bm},body=rows))
        if m%bm:
            column_groups(body,self.const(body,m//bm*bm),m%bm)
        return self.make_program(self.prologue + body, self.packing())

    def lower_masked(self):
        m, n = self.dot.shape
        if not m or not n:
            return self.make_program([], workspace_bytes=0)
        k = self.dot.args[0].shape[1]
        bm, bn, _ = self.schedule.tile
        rows, columns, reduction = [], [], []
        row_group, col_group, kk = self.value("i64"), self.value("i64"), self.value("i64")
        row_start = self.binary(rows, "mul", row_group, self.const(rows, bm))
        row_info = []
        for lane in range(bm):
            row = self.binary(rows, "add", row_start, self.const(rows, lane))
            valid = self.binary(rows, "lt", row, self.const(rows, m), "bool")
            safe_row = self.emit(rows, "select", "i64", valid, row, self.const(rows, 0))
            row_info.append((row, safe_row, valid))
        start = self.binary(columns, "mul", col_group, self.const(columns, bn))
        tile_info = []
        for tile in range(bn // self.lanes):
            col = self.binary(columns, "add", start, self.const(columns, tile * self.lanes))
            remaining = self.binary(columns, "sub", self.const(columns, n), col)
            predicate = self.emit(columns, "arm_predicate", "vpred", remaining)
            valid = self.binary(columns, "lt", col, self.const(columns, n), "bool")
            safe_col = self.emit(columns, "select", "i64", valid, col, self.const(columns, 0))
            tile_info.append((col, safe_col, predicate, valid))
        accumulators, updates, results = [], [], []
        b_vectors = [self.load_view(self.dot.args[1], (kk, safe_col), 1, predicate, reduction)
                     for _, safe_col, predicate, _ in tile_info]
        for row, safe_row, row_valid in row_info:
            scalar = self.expression(self.dot.args[0], (safe_row, kk), reduction, {})
            av = self.emit(reduction, "arm_splat", "vf32", scalar)
            for (_, _, predicate, _), bv in zip(tile_info, b_vectors):
                accumulator, result = self.value("vf32"), self.value("vf32")
                update = self.emit(reduction, "arm_fma", "vf32", predicate, accumulator, av, bv)
                accumulators.append(accumulator)
                updates.append(update)
                results.append(result)
        columns.append(Instruction("reduce_group", args=tuple(updates),
                                   attrs={"iv": kk, "extent": k, "accs": tuple(accumulators),
                                          "results": tuple(results)}, body=reduction))
        result_iterator = iter(results)
        for row, _, row_valid in row_info:
            for col, _, predicate, col_valid in tile_info:
                result = next(result_iterator)
                epilogue = []
                value = self.epilogue(self.output, row, col, predicate, result, epilogue, {})
                offset = self.binary(epilogue, "add", self.binary(epilogue, "mul", row, self.const(epilogue, n)), col)
                epilogue.append(Instruction("arm_store", args=(predicate, offset, value), attrs={"output": 0}))
                valid = self.binary(columns, "and", row_valid, col_valid, "bool")
                columns.append(Instruction("if", args=(valid,), body=epilogue))
        rows.append(Instruction("for", attrs={"iv": col_group, "extent": (n + bn - 1) // bn}, body=columns))
        body = [Instruction("for", attrs={"iv": row_group, "extent": (m + bm - 1) // bm}, body=rows)]
        return self.make_program(self.prologue + body, self.packing())


@diagnose('lowering')
def lower_sve(kernel, schedule, target, *, block_plan=None):
    from dataclasses import replace
    return replace(_lower_sve(kernel, schedule, target, block_plan=block_plan), sve_bits=target.sve_bits)


def _lower_sve(kernel, schedule, target, *, legacy_pointwise=False, legacy_matvec=False, block_plan=None):
    def finish(lowerer):
        lowerer.block_plan = block_plan
        return lowerer.lower()
    if schedule.matrix_engine != "sve":
        raise ValueError("SVE lowering requires an SVE schedule")
    from .sve_matvec import permuted_schedule, PermutedColumnLowerer
    if schedule == permuted_schedule(kernel, target, schedule.output_layout):
        return finish(PermutedColumnLowerer(kernel, schedule, target))
    if any(n.op == 'while_result' for n in kernel.nodes):
        from .range_fold import sve_program
        checked = sve_program(kernel, schedule, target)
        if checked is not None:
            return checked
    if any(node.dtype.value == 'f64' for node in kernel.nodes):
        from .sve_mixed import eligible as mixed_eligible
        if mixed_eligible(kernel):
            from .sve_reduction import SVEReductionLowerer
            if schedule.vector_loop != 'masked':
                raise NotImplementedError('mixed FP32/FP64 expressions require masked loops')
            return finish(SVEReductionLowerer(kernel, schedule, target))
        if not any(node.op == 'matmul' for node in kernel.nodes):
            from .sve_fp64_pointwise import FP64PointwiseLowerer
            return finish(FP64PointwiseLowerer(kernel, schedule, target))
        from .sve_fp64 import FP64Lowerer
        from .sve_fp64_panel import PanelLowerer
        lowerer = FP64Lowerer(kernel, schedule, target)
        if PanelLowerer.eligible(lowerer):
            lowerer = PanelLowerer(kernel, schedule, target)
        return finish(lowerer)
    has_matmul = any(node.op == "matmul" for node in kernel.nodes)
    if any(node.op == 'pow' for node in kernel.nodes):
        from .sve_reduction import SVEReductionLowerer
        if schedule.vector_loop != 'masked':
            raise NotImplementedError('power expressions require masked loops')
        return _lower_pointwise_reads(SVEReductionLowerer, kernel, schedule, target,
                                      legacy_pointwise=legacy_pointwise, block_plan=block_plan)
    if any(node.op in {'window','fold','shape_guard','take','segment_sum','bounds_check','axis_extent','axis_indices'} for node in kernel.semantic_nodes):
        from .sve_reduction import SVEReductionLowerer
        if schedule.vector_loop != 'masked':
            raise NotImplementedError('window/fold/shape-check expressions require masked vector loops')
        return finish(SVEReductionLowerer(kernel, schedule, target))
    if (len(kernel.outputs) > 1 and not has_matmul) or any(node.op in {"batched_matmul", "sum", "max", "min", "cumsum", "order_values", "order_indices", "loop_result", "conditional_result", "while_result", "cast", "gather", "scatter", "reshape", "broadcast_to", "logical_and", "logical_or", "logical_xor", "logical_not"}
           or (node.op == "index" and not has_matmul)
           or (node.op == 'constant_table' and not has_matmul)
           or (node.op == "transpose" and node.args[0].op not in {"input", "transpose", "index"} and not has_matmul)
           or (len(node.shape) > 2 and not has_matmul)
           or node.dtype.value in {"i8", "u8", "i32", "f16", "bf16"}
           or (node.dtype.value == "bool" and node.op in {"input", "constant"})
           or (node.dtype.value == "bool" and node in kernel.outputs)
           for node in kernel.nodes):
        from .sve_reduction import SVEReductionLowerer
        if schedule.vector_loop != "masked":
            raise NotImplementedError("vector loop strategies currently require standalone scalar/vector/matrix FP32 expressions")
        return _lower_pointwise_reads(SVEReductionLowerer, kernel, schedule, target,
                                      legacy_pointwise=legacy_pointwise, block_plan=block_plan)
    lowerer = SVELowerer if any(node.op == "matmul" for node in kernel.nodes) else SVEElementwiseLowerer
    products = [node for node in kernel.nodes if node.op == 'matmul']
    if (len(products) == 1 and len(products[0].shape) == 2 and products[0].shape[1] == 1
            and schedule.vector_loop == 'masked'):
        from .sve_matvec import SVEMatvecLowerer
        if schedule.math_mode == 'fast' and not legacy_matvec:
            from .sve_matvec_k import GuardedLowerer
            return finish(GuardedLowerer(kernel, schedule, target))
        if legacy_matvec:
            return finish(SVEMatvecLowerer(kernel, schedule, target))
        from .sve_output_sweep import OutputSweepLowerer
        return finish(OutputSweepLowerer(kernel, schedule, target))
    return _lower_pointwise_reads(lowerer, kernel, schedule, target, block_plan=block_plan)


def _lower_pointwise_reads(lowerer_type, kernel, schedule, target, *, legacy_pointwise=False, block_plan=None):
    from dataclasses import replace
    from .sve_column_pointwise import lower_column_pointwise
    from .pointwise_linear import lower_linear_pointwise

    if not legacy_pointwise:
        from .sve_indexed_recurrence import lower as lower_recurrence
        recurrence = lower_recurrence(kernel, schedule, target)
        if recurrence is not None:
            return recurrence
        from .sve_affine_reads import AffineReadLowerer, eligible
        if eligible(kernel, schedule):
            affine = AffineReadLowerer(kernel, schedule, target)
            affine.block_plan = block_plan
            return lower_linear_pointwise(affine, affine.lower(), target)

    original = lowerer_type(kernel, schedule, target)
    original.block_plan = block_plan
    if not legacy_pointwise and len(kernel.outputs) == 1 and kernel.outputs[0].op == 'cast':
        from .sve_word_fields import lower as lower_word_fields
        words = lower_word_fields(original)
        if words is not None:
            return words
    def finish(program):
        if legacy_pointwise:
            return program
        program = lower_column_pointwise(original, program, target)
        return lower_linear_pointwise(original, program, target)

    packed = original.lower()
    views = tuple(original.packed_views)
    if (not views or original.materialized or original.region_plan
            or not all(_direct_pointwise_view(original, node) for node, _ in views)):
        return finish(packed)

    # Dispatch once per kernel, not per vector. Large strides keep blocked
    # preparation; fully contiguous inputs retain the original load sequence.
    guard = []
    short, strided = original.const(guard, True, 'bool'), original.const(guard, False, 'bool')
    for node, axis in views:
        stride = original.view_stride(node, axis, guard)
        low = original.binary(guard, 'ge', stride, original.const(guard, -4), 'bool')
        high = original.binary(guard, 'le', stride, original.const(guard, 4), 'bool')
        short = original.binary(guard, 'and', short, original.binary(guard, 'and', low, high, 'bool'), 'bool')
        different = original.binary(guard, 'ne', stride, original.const(guard, 1), 'bool')
        strided = original.emit(guard, 'select', 'bool', different, different, strided)
    use_direct = original.binary(guard, 'and', short, strided, 'bool')
    use_packed = original.binary(guard, 'eq', use_direct, original.const(guard, False, 'bool'), 'bool')
    direct = lowerer_type(kernel, schedule, target)
    direct.block_plan = block_plan
    direct.counter = original.counter
    direct.pointwise_direct_reads = True
    unpacked = direct.lower()
    original.counter = direct.counter
    if unpacked.workspace_bytes or unpacked.setup or unpacked.preparations:
        return finish(packed)
    setup = guard + [Instruction('if', args=(use_packed,), body=packed.setup)]
    body = [Instruction('if', args=(use_direct,), body=unpacked.body),
            Instruction('if', args=(use_packed,), body=packed.body)]
    # Keep the original static workspace capacity for the fallback. Preparation
    # is conditional and cannot be exported as an unconditional reusable pack.
    combined = replace(packed, setup=setup, body=body, preparations=())
    return finish(combined)


class SVEElementwiseLowerer(ArmFP32Lowerer):
    def __init__(self, kernel, schedule, target):
        super().__init__(kernel, schedule, target)
        self.prefetch_target = target

    def lower(self):
        from dataclasses import replace
        from .pointwise_groups import uses_groups
        from .cache_local_pointwise import uses_split
        schedule = self.schedule
        if (getattr(self, 'pointwise_direct_reads', False)
                and (uses_groups(self.kernel, schedule, self.lanes)
                     or uses_split(self.kernel, schedule, self.lanes))):
            self.schedule = replace(schedule, tile=(1, self.lanes, 1), vector_loop='masked')
            try:
                return self._lower()
            finally:
                self.schedule = schedule
        return self._lower()

    def _lower(self):
        from .l2_stream_prefix import lower_prefix
        return lower_prefix(self, self._lower_default)

    def _lower_default(self):
        from .sve_materialize import lower_transpose
        materialized = lower_transpose(self)
        if materialized is not None:
            return materialized
        anchor = next((node for node in self.kernel.nodes if node.op == 'exp'), None)
        if anchor is None and self.schedule.math_mode == 'fast':
            from .sve_root_math import root_kind
            anchor = next((node for node in reversed(self.kernel.nodes) if root_kind(node)), None)
        if anchor is None:
            from .sve_trigonometry import grouped_trig_anchor, _use_trig_instructions
            if _use_trig_instructions(self):
                anchor = grouped_trig_anchor(self.kernel)
        columns = self.output.shape[-1] if self.output.shape else 1
        grouped = anchor is not None and 2 * self.lanes <= self.schedule.tile[1] <= columns
        if self.schedule.vector_loop == "masked" and not grouped: return self.lower_masked()
        shape = self.output.shape
        m, n = shape if len(shape) == 2 else (1, shape[0] if shape else 1)
        if not m or not n:
            return self.make_program([], workspace_bytes=0)
        bm, bn, _ = self.schedule.tile
        rows = []
        row_group = self.value("i64")
        row_base = self.binary(rows, "mul", row_group, self.const(rows, bm))
        predicates = {}

        def emit_columns(body, column_base, count):
            for row_lane in range(bm):
                row = self.binary(body, "add", row_base, self.const(body, row_lane))
                row_valid = self.binary(body, "lt", row, self.const(body, m), "bool")
                if grouped and count == bn:
                    predicate = predicates.get(self.lanes)
                    if predicate is None:
                        predicate = self.emit(self.prologue, 'arm_full_predicate', 'vpred')
                        predicates[self.lanes] = predicate
                    nested = []
                    for start in range(0, count // self.lanes, 4):
                        width = min(4, count // self.lanes - start)
                        columns = [self.binary(nested, 'add', column_base,
                                              self.const(nested, (start + lane) * self.lanes))
                                   for lane in range(width)]
                        caches = [{} for _ in columns]
                        from .sve_root_math import root_kind, root_input
                        source = root_input(anchor) if root_kind(anchor) else anchor.args[0]
                        values = [self.epilogue(source, row, col, predicate, None, nested, cache)
                                  for col, cache in zip(columns, caches)]

                        def consume(block, results):
                            for col, cache, result in zip(columns, caches, results):
                                result = self.epilogue(self.output, row, col, predicate, None, block,
                                                       {**cache, anchor: result})
                                offset = self.binary(block, 'add', self.binary(block, 'mul', row,
                                                    self.const(block, n)), col)
                                block.append(Instruction('arm_store', args=(predicate, offset, result), attrs={'output': 0}))

                        if anchor.op == 'exp':
                            from .approximate_exp import group_for_node
                            group_for_node(anchor, self, predicate, values, nested, consume)
                        elif root_kind(anchor):
                            from .sve_root_math import root_group_f32
                            root_group_f32(self, predicate, values, nested, root_kind(anchor), consume)
                        else:
                            from .sve_trigonometry import trig_group_f32
                            trig_group_f32(self, predicate, values, nested, anchor.op, consume)
                    body.append(Instruction('if', args=(row_valid,), body=nested))
                    continue
                for column_lane in range((count + self.lanes - 1) // self.lanes):
                    active = min(self.lanes, count - column_lane * self.lanes)
                    if active not in predicates:
                        if active == self.lanes and self.schedule.vector_loop == "split-full":
                            predicates[active] = self.emit(self.prologue, "arm_full_predicate", "vpred")
                        else:
                            predicates[active] = self.emit(self.prologue, "arm_predicate", "vpred",
                                                          self.const(self.prologue, active))
                    predicate = predicates[active]
                    nested = []
                    col = self.binary(nested, "add", column_base, self.const(nested, column_lane * self.lanes))
                    result = self.epilogue(self.output, row, col, predicate, None, nested, {})
                    offset = self.binary(nested, "add", self.binary(nested, "mul", row, self.const(nested, n)), col)
                    nested.append(Instruction("arm_store", args=(predicate, offset, result), attrs={"output": 0}))
                    body.append(Instruction("if", args=(row_valid,), body=nested))

        # Full columns share a constant predicate; only the final block is partial.
        if n // bn:
            columns, column_group = [], self.value("i64")
            column_base = self.binary(columns, "mul", column_group, self.const(columns, bn))
            emit_columns(columns, column_base, bn)
            rows.append(Instruction("for", attrs={"iv": column_group, "extent": n // bn}, body=columns))
        if n % bn:
            emit_columns(rows, self.const(rows, n // bn * bn), n % bn)
        body = [Instruction("for", attrs={"iv": row_group, "extent": (m + bm - 1) // bm}, body=rows)]
        from .pointwise_groups import group_body, uses_groups
        body = self.prologue + body
        if uses_groups(self.kernel, self.schedule, self.lanes):
            body = group_body(body)
        from .stream_prefetch import apply
        return apply(self, self.make_program(body, self.packing()), self.prefetch_target)

    def lower_masked(self):
        shape = self.output.shape
        m, n = shape if len(shape) == 2 else (1, shape[0] if shape else 1)
        if not m or not n:
            return self.make_program([], workspace_bytes=0)
        bm, bn, _ = self.schedule.tile
        rows, columns = [], []
        row_group, column_group = self.value("i64"), self.value("i64")
        row_base = self.binary(rows, "mul", row_group, self.const(rows, bm))
        column_base = self.binary(columns, "mul", column_group, self.const(columns, bn))
        for row_lane in range(bm):
            row = self.binary(columns, "add", row_base, self.const(columns, row_lane))
            row_valid = self.binary(columns, "lt", row, self.const(columns, m), "bool")
            for column_lane in range(bn // self.lanes):
                col = self.binary(columns, "add", column_base, self.const(columns, column_lane * self.lanes))
                col_valid = self.binary(columns, "lt", col, self.const(columns, n), "bool")
                valid = self.binary(columns, "and", row_valid, col_valid, "bool")
                nested = []
                remaining = self.binary(nested, "sub", self.const(nested, n), col)
                predicate = self.emit(nested, "arm_predicate", "vpred", remaining)
                result = self.epilogue(self.output, row, col, predicate, None, nested, {})
                offset = self.binary(nested, "add", self.binary(nested, "mul", row, self.const(nested, n)), col)
                nested.append(Instruction("arm_store", args=(predicate, offset, result), attrs={"output": 0}))
                columns.append(Instruction("if", args=(valid,), body=nested))
        rows.append(Instruction("for", attrs={"iv": column_group, "extent": (n + bn - 1) // bn}, body=columns))
        body = [Instruction("for", attrs={"iv": row_group, "extent": (m + bm - 1) // bm}, body=rows)]
        return self.make_program(self.prologue + body, self.packing())
