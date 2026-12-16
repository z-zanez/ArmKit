"""Common scalar loop lowering used by both native IR and source emitters.

This is the correctness path. SME/SVE schedules are not silently lowered here.
"""

from dataclasses import dataclass, field, replace
import math

from .schedule import Schedule
from .types import broadcast_shape
from .indexing import index_map
from .diagnostics import diagnose
from .region_schedule import configure, scoped_region
from .reference_views import bind_reference, lower_address
from .scatter_updates import track_loop_completion, track_destinations
from .snapshot_reuse import scoped as scoped_read_snapshots, lower as reuse_read_snapshot
from .reference_ranges import scoped as scoped_reference_ranges
from .resources import current_resources


@dataclass(frozen=True)
class Value:
    name: str
    dtype: str


def iter_values(item):
    """Visit operands in nested IR metadata, preserving order and duplicates."""
    if isinstance(item, Value):
        yield item
    elif isinstance(item, dict):
        for value in item.values():
            yield from iter_values(value)
    elif isinstance(item, (tuple, list)):
        for value in item:
            yield from iter_values(value)


@dataclass
class Instruction:
    op: str
    result: Value | None = None
    args: tuple = ()
    attrs: dict = field(default_factory=dict)
    body: list = field(default_factory=list)
    # Analysis provenance is not part of instruction semantics or attribute schemas.
    operand_preparation: bool = field(default=False, compare=False, repr=False, kw_only=True)


@dataclass
class LoopProgram:
    kernel: object
    schedule: Schedule
    body: list
    stride_count: int
    setup: list = field(default_factory=list)
    workspace_bytes: int = 0
    workspace_plan: dict | None = None
    region_plan: list | None = None
    block_plan: dict | None = None
    preparations: tuple = ()
    allocations: tuple = ()
    workspace_references: tuple = ()
    sve_bits: int | None = None
    internal_inputs: tuple = ()
    expression_costs: tuple = ()
    execution_resources: object = field(default_factory=current_resources)
    lowering_decisions: tuple = field(default=(), compare=False, repr=False, kw_only=True)
    storage_analysis: dict | None = field(default=None, compare=False, repr=False, kw_only=True)


def reduction_identity(node):
    if node.op == "sum": return 0
    if node.dtype.floating: return float("-inf") if node.op == "max" else float("inf")
    limits = {"i8": (-128, 127), "u8": (0, 255), "i32": (-2147483648, 2147483647)}
    return limits[node.dtype.value][0 if node.op == "max" else 1]


class Lowerer:
    def __init__(self, kernel, schedule):
        self.kernel = kernel
        self.schedule = schedule
        schedule.validate_scalar()
        if schedule.selection_block:
            from .ordering import validate_selection
            validate_selection(kernel, schedule)
        configure(self, kernel, schedule)
        self.counter = 0
        self.materialized = {}
        self.filling_materialized = set()
        self.region_values = {}
        self.loop_states = {}
        self.loop_bodies = {}
        self.loop_result_uses = {}
        self.conditional_states = {}
        self.while_states = {}
        self.order_states = {}
        self.workspace_bytes = 0
        self.workspace_buffers = {}
        self.workspace_rotations = {}
        self.preparations = []
        self.expression_costs = []
        self.planned_block_regions = []
        self.inputs = {node: i for i, node in enumerate(kernel.inputs)}
        from .atomic_memory import BufferRef
        self.buffer_refs = {node: BufferRef('input', i) for node, i in self.inputs.items()
                            if node.op == 'buffer_input'}
        self.reference_sources = {}
        self.strides = {}
        offset = 0
        for node in kernel.inputs:
            self.strides[node] = offset
            offset += len(node.shape)
        self.stride_count = offset
        for node in kernel.semantic_nodes:
            self.validate_node(node)
        from .assertions import assertion_messages
        assertion_messages(kernel)

    @diagnose('lowering', argument=1)
    def validate_node(self, node):
        schedule = self.schedule
        if any(type(d) is not int for d in node.shape):
            raise ValueError("specialize symbolic dimensions before lowering")
        if node.op == "cast" and dict(node.attrs).get("saturate") and schedule.math_mode == "fast":
            raise NotImplementedError("saturating casts require strict special-value semantics")
        if node.op == 'bitcast' and schedule.math_mode != 'strict':
            raise NotImplementedError('bitcast requires strict representation semantics')
        if node.op == 'fma' and schedule.math_mode != 'strict':
            raise NotImplementedError('explicit fma requires strict single-rounding semantics')
        if node.op in {'sin', 'cos'} and schedule.math_mode != 'strict':
            raise NotImplementedError('trigonometric operations require strict special-value semantics')
        if node.op in {'floor', 'ceil', 'trunc', 'round_even'} and schedule.math_mode != 'strict':
            raise NotImplementedError('floating rounding requires strict special-value semantics')
        if node.op == "scatter" and schedule.math_mode != "strict":
            raise NotImplementedError("ordered scatter requires strict numerical semantics")
        if node.op == "cumsum" and schedule.math_mode != "strict":
            raise NotImplementedError("ordered scan requires strict numerical semantics")
        if node.op == 'segment_sum' and schedule.math_mode != 'strict':
            raise NotImplementedError('ordered segmented sums require strict numerical semantics')
        if node.op in {"argmax", "argmin"} and schedule.math_mode != "strict":
            raise NotImplementedError("indexed reductions require strict NaN and tie semantics")
        if node.op in {"order_values", "order_indices"} and schedule.math_mode != "strict":
            raise NotImplementedError("ordering requires strict NaN and tie semantics")
        if node.op in {'loop_result', 'while_result'} and schedule.math_mode != 'strict':
            raise NotImplementedError('stateful loops require strict numerical semantics')
        if node.op == 'conditional_result' and schedule.math_mode != 'strict':
            raise NotImplementedError('conditional regions require strict numerical semantics')

    def value(self, dtype):
        self.counter += 1
        return Value(f"v{self.counter}", dtype)

    def emit(self, body, op, dtype, *args, **attrs):
        if op == 'cast' and args[0].dtype == 'bf16':
            decoded = self.emit(body, 'bf16_decode', 'f32', args[0])
            return decoded if dtype == 'f32' else self.emit(body, 'cast', dtype, decoded, **attrs)
        if op == 'cast' and dtype == 'bf16':
            return self.emit(body, 'bf16_encode', 'bf16', self.cast(body, args[0], 'f64'))
        if op in {'lt', 'gt', 'le', 'ge', 'eq', 'ne'} and args[0].dtype == 'bf16':
            return self.emit(body, op, dtype, *(self.cast(body, a, 'f32') for a in args), **attrs)
        if dtype in {'f16', 'bf16'} and op in {'add','sub','mul','div','exp','log','sqrt','tanh','abs','maximum','minimum'}:
            wide = tuple(self.cast(body, arg, 'f32') for arg in args)
            return self.cast(body, self.emit(body, op, 'f32', *wide, **attrs), dtype)
        value = self.value(dtype)
        body.append(Instruction(op, value, args, attrs))
        return value

    def const(self, body, value, dtype="i64"):
        return self.emit(body, "constant", dtype, value=value)

    def record_workspace(self, base, size, *, pinned=False):
        old = self.workspace_buffers.get(base, dict(size=0, pinned=False))
        if old['size'] and size and old['size'] != size:
            raise ValueError('different workspace allocations share a base')
        self.workspace_buffers[base] = dict(size=max(old['size'], size), pinned=old['pinned'] or pinned)

    def reserve_workspace(self, size, *, pinned=False):
        base = self.workspace_bytes
        size = (size + 63) // 64 * 64
        self.record_workspace(base, size, pinned=pinned)
        self.workspace_bytes += size
        return base

    def workspace_base(self, body, base, unit=1, addend=0):
        original = self.emit(body, 'constant', 'i64', value=base // unit + addend,
                             _workspace_base=base, _workspace_unit=unit, _workspace_addend=addend)
        if base not in self.workspace_rotations: return original
        partner, phase = self.workspace_rotations[base]
        alternate = self.emit(body, 'constant', 'i64', value=partner // unit + addend,
                              _workspace_base=partner, _workspace_unit=unit, _workspace_addend=addend)
        return self.emit(body, 'select', 'i64', phase, alternate, original)

    def workspace_begin(self, node):
        base = self.materialized[node][0]
        if base in self.workspace_rotations:
            # A rotating write overwrites only one member, so neither is killed.
            return Instruction('workspace_touch', attrs={'buffers': (base, self.workspace_rotations[base][0])})
        return Instruction('workspace_begin', attrs={'buffer': base})

    def rotate_states(self, current, following, phase):
        for left, right in zip(current, following):
            a, b = self.materialized[left][0], self.materialized[right][0]
            # Fixed scalar slots preserve the backend's scalar-promotion path.
            if math.prod(left.shape) <= 1: continue
            self.workspace_rotations[a] = (b, phase)
            self.workspace_rotations[b] = (a, phase)

    def iteration_phase(self, body, count):
        remainder = self.emit(body, 'rem', 'i64', count, self.const(body, 2))
        # Negative trip counts execute zero iterations and select the initial slot.
        return self.emit(body, 'gt', 'bool', remainder, self.const(body, 0))

    def make_program(self, body, setup=None, workspace_bytes=None, *, access_guard=None):
        from .workspace import plan_workspace
        from .preparation_work import mark_declared
        setup = mark_declared(setup or [], self.preparations)
        from .output_layout import lower_output_views
        from .access_versioning import optimize_body
        body = optimize_body(self,body,access_guard=access_guard)
        body = lower_output_views(self, body)
        from .loop_bounds import tighten_loop_bounds
        body = tighten_loop_bounds(self, body, setup or ())
        from .integer_coordinates import simplify_coordinates
        body = simplify_coordinates(body, setup or ())
        from .half_conversion import needs_bfloat_simplification, simplify_bfloat_rounding
        if needs_bfloat_simplification(body, setup or ()):
            body, setup = simplify_bfloat_rounding(body, setup or ())
        size = getattr(self, 'workspace_floats', self.workspace_bytes // 4) * 4 if workspace_bytes is None else workspace_bytes
        program = LoopProgram(self.kernel, self.schedule, body, self.stride_count, setup or [], size)
        program.preparations = tuple(self.preparations)
        program.expression_costs = tuple(self.expression_costs)
        if self.planned_block_regions:
            program.block_plan = dict(regions=self.planned_block_regions)
        if self.region_plan: program.region_plan = list(self.region_plan.values())
        pairs = tuple((base, entry[0]) for base, entry in self.workspace_rotations.items())
        return plan_workspace(program, self.workspace_buffers if body or setup else {}, rotation_pairs=pairs)

    def cast(self, body, value, dtype):
        return value if value.dtype == dtype else self.emit(body, "cast", dtype, value)

    def broadcast_indices(self, body, indices, shape):
        if not shape: return ()
        return tuple(self.const(body, 0) if dim == 1 else idx
                     for idx, dim in zip(indices[-len(shape):], shape))

    def unravel(self, shape, linear, body):
        indices = []
        for dim in reversed(shape):
            divisor = self.const(body, dim)
            indices.append(self.emit(body, "rem", "i64", linear, divisor))
            linear = self.emit(body, "idiv", "i64", linear, divisor)
        return tuple(reversed(indices))

    def index_coordinates(self, node, indices, body):
        mapped = []
        for axis, start, step in index_map(node.args[0].shape, node.attr("index")):
            origin = self.const(body, start)
            if axis is not None:
                term = self.emit(body, "mul", "i64", indices[axis], self.const(body, step))
                origin = self.emit(body, "add", "i64", origin, term)
            mapped.append(origin)
        return tuple(mapped)

    def materialized_offset(self, node, indices, body):
        base, storage = self.materialized[node]
        offset = self.const(body, 0)
        for index, dim in zip(indices, node.shape):
            offset = self.emit(body, "add", "i64", self.emit(body, "mul", "i64", offset, self.const(body, dim)), index)
        width = 8 if storage == "f64" else (2 if storage in {'f16', 'bf16'} else 4)
        return self.emit(body, "add", "i64", self.workspace_base(body, base),
                         self.emit(body, "mul", "i64", offset, self.const(body, width)))

    def materialized_load(self, node, indices, body):
        offset = self.materialized_offset(node, indices, body)
        value = self.emit(body, "workspace_load", self.materialized[node][1], offset)
        if self.materialized[node][1] in {'f16', 'bf16'}:
            # Preserve the old widened snapshot's scalar conversion boundary.
            value = self.cast(body, value, 'f32')
        return self.cast(body, value, node.dtype.value)

    def materialized_store(self, node, indices, value, body):
        offset = self.materialized_offset(node, indices, body)
        value = self.cast(body, value, self.materialized[node][1])
        body.append(Instruction("workspace_store", args=(offset, value)))

    def scatter_combine(self, node, index, value, body):
        reduction = node.attr("reduction")
        if reduction != "replace":
            old = self.materialized_load(node, (index,), body)
            operation = {"add": "add", "max": "maximum", "min": "minimum"}[reduction]
            value = self.emit(body, operation, node.dtype.value, old, value)
        self.materialized_store(node, (index,), value, body)

    def scalar_scatter(self, node):
        base, indexed, values, mask = node.args
        count = node.shape[0]
        if count == 0: return []
        from .scatter_updates import donate
        donated = donate(self, node)
        body = [self.workspace_begin(node) if donated is None else
                Instruction('workspace_touch', attrs={'buffers': (donated,)})]
        if donated is None:
            initialize, position = [], self.value("i64")
            value = self.expression(base, (position,), initialize, {})
            self.materialized_store(node, (position,), value, initialize)
            body.append(Instruction("for", attrs={"iv": position, "extent": count}, body=initialize))
        shape = broadcast_shape(indexed.shape, broadcast_shape(values.shape, mask.shape))
        count = math.prod(shape)
        if not count: return body
        updates, position = [], self.value("i64")
        coordinates = self.unravel(shape, position, updates)
        cache = {}
        args = [self.expression(arg, self.broadcast_indices(updates, coordinates, arg.shape), updates, cache)
                for arg in (indexed, values, mask)]
        index, value, predicate = args
        index = self.cast(updates, index, "i64")
        lower = self.emit(updates, "gt", "bool", index, self.const(updates, -1))
        upper = self.emit(updates, "lt", "bool", index, self.const(updates, node.shape[0]))
        valid = self.emit(updates, "and", "bool", predicate, self.emit(updates, "and", "bool", lower, upper))
        nested = []
        self.scatter_combine(node, index, value, nested)
        updates.append(Instruction("if", args=(valid,), body=nested))
        body.append(Instruction("for", attrs={"iv": position, "extent": count}, body=updates))
        return body

    def scalar_scan(self, node):
        if not math.prod(node.shape): return []
        axis, length = node.attr("axis"), node.shape[node.attr("axis")]
        independent = node.shape[:axis] + node.shape[axis + 1:]
        body, sequence, step = [self.workspace_begin(node)], [], []
        line, position = self.value("i64"), self.value("i64")
        indices = list(self.unravel(independent, line, sequence))
        index = (self.emit(step, "sub", "i64", self.const(step, length - 1), position)
                 if node.attr("reverse") else position)
        indices.insert(axis, index)
        accumulator, result = self.value(node.dtype.value), self.value(node.dtype.value)
        term = self.cast(step, self.expression(node.args[0], tuple(indices), step, {}), node.dtype.value)
        update = self.emit(step, "add", node.dtype.value, accumulator, term)
        self.materialized_store(node, tuple(indices), accumulator if node.attr("exclusive") else update, step)
        sequence.append(Instruction("reduce", result, (update,),
            {"iv": position, "acc": accumulator, "extent": length, "initial": 0}, step))
        body.append(Instruction("for", attrs={"iv": line, "extent": math.prod(independent)}, body=sequence))
        return body

    @diagnose('lowering', argument=1)
    def expression(self, node, indices, body, cache):
        # Broadcast singleton coordinates are always zero, even when separate
        # callers emitted different SSA constants for that same coordinate.
        key = (node, tuple(0 if dim == 1 else x.name for dim, x in zip(node.shape, indices)))
        if key in cache: return cache[key]
        dtype = node.dtype.value
        if node in self.region_values:
            value = self.region_values[node]
        elif node in self.materialized:
            value = self.materialized_load(node, indices, body)
        elif node.op == "input":
            offset = self.const(body, 0)
            for axis, index in enumerate(indices):
                stride = self.emit(body, "stride", "i64", slot=self.strides[node] + axis)
                term = self.emit(body, "mul", "i64", index, stride)
                offset = self.emit(body, "add", "i64", offset, term)
            value = self.emit(body, "load", dtype, offset, input=self.inputs[node])
        elif node.op == "constant":
            value = self.const(body, node.attr("value"), dtype)
        elif node.op == 'constant_table':
            from .constants import table_name
            value = self.emit(body,'table_load',dtype,indices[0],table=table_name(dtype,node.attr('values')),
                              size=len(node.attr('values')))
        elif node.op == 'memory_token':
            if node.args[0] not in self.materialized:
                self.expression(node.args[0], (), body, cache)
            value = self.const(body, 0, 'i32')
        elif node.op == 'memory_anchor':
            value = self.const(body, 0, 'i32')
        elif node.op == 'buffer_input' or node.op.startswith('memory_'):
            raise ValueError('memory references cannot be loaded as values or effects recomputed')
        elif node.op == 'after':
            self.expression(node.args[0], (), body, cache)
            value = self.expression(node.args[1], indices, body, cache)
        elif node.op == 'arange':
            offset = self.emit(body, 'mul', 'i64', indices[0], self.const(body, node.attr('step')))
            value = self.cast(body, self.emit(body, 'add', 'i64', offset, self.const(body, node.attr('start'))), 'i32')
        elif node.op == 'axis_extent':
            value = self.const(body,node.args[0].shape[node.attr('axis')],'i32')
        elif node.op == 'axis_indices':
            value = self.cast(body,indices[0],'i32')
        elif node.op == 'shape_guard':
            value = self.expression(node.args[0],indices,body,cache)
        elif node.op in {'take','segment_sum','bounds_check'}:
            from .segmented import lower_check, lower_value
            value = lower_check(self,node,body) if node.op == 'bounds_check' else lower_value(self,node,indices,body)
        elif node.op == 'fold':
            source,axis = node.args[0],node.attr('axis')
            offset,acc = self.value('i64'),self.value(dtype)
            inner = []
            delta = self.emit(inner,'add','i64',indices[axis],self.const(inner,node.attr('padding')[0]))
            delta = self.emit(inner,'sub','i64',delta,self.emit(inner,'mul','i64',offset,self.const(inner,node.attr('dilation'))))
            divisor = self.const(inner,node.attr('stride'))
            position = self.emit(inner,'idiv','i64',delta,divisor)
            remainder = self.emit(inner,'rem','i64',delta,divisor)
            aligned = self.emit(inner,'eq','bool',remainder,self.const(inner,0))
            low = self.emit(inner,'gt','bool',position,self.const(inner,-1))
            high = self.emit(inner,'lt','bool',position,self.const(inner,source.shape[axis]))
            valid = self.emit(inner,'and','bool',aligned,self.emit(inner,'and','bool',low,high))
            coordinates = list(indices)+[offset]
            coordinates[axis] = position
            nested = []
            loaded = self.cast(nested,self.expression(source,tuple(coordinates),nested,{}),dtype)
            updated = self.emit(nested,'add',dtype,acc,loaded)
            selected = self.value(dtype)
            inner.append(Instruction('if_value',selected,(valid,updated,acc),body=nested))
            value = self.value(dtype)
            body.append(Instruction('reduce',value,(selected,),
                                    {'iv':offset,'acc':acc,'extent':source.shape[-1]},inner))
        elif node.op == 'window':
            source, axis = node.args[0], node.attr('axis')
            offset = self.emit(body, 'mul', 'i64', indices[axis], self.const(body, node.attr('stride')))
            lane = self.emit(body, 'mul', 'i64', indices[-1], self.const(body, node.attr('dilation')))
            offset = self.emit(body, 'add', 'i64', offset, lane)
            offset = self.emit(body, 'sub', 'i64', offset, self.const(body, node.attr('padding')[0]))
            lower = self.emit(body, 'gt', 'bool', offset, self.const(body, -1))
            upper = self.emit(body, 'lt', 'bool', offset, self.const(body, source.shape[axis]))
            valid = self.emit(body, 'and', 'bool', lower, upper)
            coordinates = list(indices[:-1])
            coordinates[axis] = offset
            nested = []
            loaded = self.expression(source, tuple(coordinates), nested, {})
            zero = self.const(body, False if dtype == 'bool' else 0, dtype)
            value = self.value(dtype)
            body.append(Instruction('if_value', value, (valid, loaded, zero), body=nested))
        elif node.op == "reshape":
            linear = self.const(body, 0)
            for index, extent in zip(indices, node.shape):
                linear = self.emit(body, "add", "i64",
                    self.emit(body, "mul", "i64", linear, self.const(body, extent)), index)
            source_indices = self.unravel(node.args[0].shape, linear, body)
            value = self.expression(node.args[0], source_indices, body, cache)
        elif node.op == "broadcast_to":
            source = node.args[0]
            value = self.expression(source, self.broadcast_indices(body, indices, source.shape), body, cache)
        elif node.op == "index":
            value = self.expression(node.args[0], self.index_coordinates(node, indices, body), body, cache)
        elif node.op == "transpose":
            inverse = [None] * len(indices)
            for out_axis, in_axis in enumerate(node.attr("axes")):
                inverse[in_axis] = indices[out_axis]
            value = self.expression(node.args[0], tuple(inverse), body, cache)
        elif node.op == "gather":
            source, indexed, masked, fallback = node.args
            index = self.expression(indexed, self.broadcast_indices(body, indices, indexed.shape), body, cache)
            mask = self.expression(masked, self.broadcast_indices(body, indices, masked.shape), body, cache)
            other = self.expression(fallback, self.broadcast_indices(body, indices, fallback.shape), body, cache)
            index = self.cast(body, index, "i64")
            lower = self.emit(body, "gt", "bool", index, self.const(body, -1))
            upper = self.emit(body, "lt", "bool", index, self.const(body, source.shape[0]))
            valid = self.emit(body, "and", "bool", mask, self.emit(body, "and", "bool", lower, upper))
            nested = []
            loaded = self.expression(source, (index,), nested, {})
            value = self.value(dtype)
            body.append(Instruction("if_value", value, (valid, loaded, other), body=nested))
        elif node.op == "block_scaled_matmul":
            bm, bn, bk = node.attr("block")
            length = node.args[0].shape[1]
            groups = (length + bk - 1) // bk
            group, total = self.value("i64"), self.value("f32")
            grouped = []
            start = self.emit(grouped, "mul", "i64", group, self.const(grouped, bk))
            remaining = self.emit(grouped, "sub", "i64", self.const(grouped, length), start)
            full = self.emit(grouped, "gt", "bool", remaining, self.const(grouped, bk))
            count = self.emit(grouped, "select", "i64", full, self.const(grouped, bk), remaining)
            inner, iv, partial_acc = [], self.value("i64"), self.value("i32")
            k = self.emit(inner, "add", "i64", start, iv)
            left = self.cast(inner, self.expression(node.args[0], (indices[0], k), inner, {}), "i32")
            right = self.cast(inner, self.expression(node.args[1], (k, indices[1]), inner, {}), "i32")
            product = self.emit(inner, "mul", "i32", left, right)
            update = self.emit(inner, "add", "i32", partial_acc, product)
            partial = self.value("i32")
            grouped.append(Instruction("reduce", partial, (update,),
                                       {"iv": iv, "acc": partial_acc, "extent": count}, inner))
            row_block = self.emit(grouped, "idiv", "i64", indices[0], self.const(grouped, bm))
            col_block = self.emit(grouped, "idiv", "i64", indices[1], self.const(grouped, bn))
            left_scale = self.expression(node.args[2], (row_block, group), grouped, {})
            right_scale = self.expression(node.args[3], (group, col_block), grouped, {})
            contribution = self.emit(grouped, "mul", "f32", self.cast(grouped, partial, "f32"), left_scale)
            contribution = self.emit(grouped, "mul", "f32", contribution, right_scale)
            update = self.emit(grouped, "add", "f32", total, contribution)
            value = self.value("f32")
            body.append(Instruction("reduce", value, (update,),
                                    {"iv": group, "acc": total, "extent": groups}, grouped))
        elif node.op in {"argmax", "argmin"}:
            source, axis = node.args[0], node.attr("axis")
            storage = source.dtype.accumulator.value
            iv, acc, best = self.value("i64"), self.value(storage), self.value("i32")
            nested, source_indices = [], list(indices)
            if node.attr("keepdims"): source_indices[axis] = iv
            else: source_indices.insert(axis, iv)
            term = self.cast(nested, self.expression(source, tuple(source_indices), nested, cache.copy()), storage)
            chosen = self.indexed_choose(node, acc, best, term, nested)
            update = self.emit(nested, "select", storage, chosen, term, acc)
            index = self.emit(nested, "select", "i32", chosen, self.cast(nested, iv, "i32"), best)
            value = self.value("i32")
            body.append(Instruction("reduce_group", args=(update, index), attrs={
                "iv": iv, "extent": source.shape[axis], "accs": (acc, best),
                "results": (self.value(storage), value), "initials": (0, -1)}, body=nested))
        elif node.op in {"sum", "max", "min", "matmul", "batched_matmul"}:
            reduction_body = []
            iv, acc = self.value("i64"), self.value(dtype)
            loop_cache = cache.copy()
            if node.op in {"matmul", "batched_matmul"}:
                length = node.args[0].shape[-1]
                left, right = (indices[-2], iv), (iv, indices[-1])
                if node.op == "batched_matmul":
                    left = self.broadcast_indices(reduction_body, indices[:-2], node.args[0].shape[:-2]) + left
                    right = self.broadcast_indices(reduction_body, indices[:-2], node.args[1].shape[:-2]) + right
                lhs = self.expression(node.args[0], left, reduction_body, loop_cache)
                rhs = self.expression(node.args[1], right, reduction_body, loop_cache)
                lhs, rhs = self.cast(reduction_body, lhs, dtype), self.cast(reduction_body, rhs, dtype)
                term = self.emit(reduction_body, "mul", dtype, lhs, rhs)
            else:
                axis = node.attr("axis")
                length = node.args[0].shape[axis]
                source_indices = list(indices)
                if node.attr("keepdims"): source_indices[axis] = iv
                else: source_indices.insert(axis, iv)
                term = self.expression(node.args[0], tuple(source_indices), reduction_body, loop_cache)
                term = self.cast(reduction_body, term, dtype)
            operation = {"max": "maximum", "min": "minimum"}.get(node.op, "add")
            update = self.emit(reduction_body, operation, dtype, acc, term)
            value = self.value(dtype)
            body.append(Instruction("reduce", value, (update,),
                                    {"iv": iv, "acc": acc, "extent": length,
                                     "initial": 0 if node.op in {"matmul", "batched_matmul"} else reduction_identity(node)}, reduction_body))
        else:
            args = [self.expression(arg, self.broadcast_indices(body, indices, arg.shape), body, cache)
                    for arg in node.args]
            from .integer import INTEGER_OPS, lower_integer
            value = (lower_integer(self, node, args, body) if node.op in INTEGER_OPS else
                     self.emit(body, node.op, dtype, *args, **dict(node.attrs)))
        cache[key] = value
        return value

    def indexed_choose(self, node, previous, index, term, body):
        better = self.emit(body, "gt" if node.op == "argmax" else "lt", "bool", term, previous)
        if node.args[0].dtype.floating:
            old_number = self.emit(body, "eq", "bool", previous, previous)
            new_nan = self.emit(body, "logical_not", "bool", self.emit(body, "eq", "bool", term, term))
            better = self.emit(body, "logical_and", "bool", old_number,
                               self.emit(body, "logical_or", "bool", new_nan, better))
        unset = self.emit(body, "lt", "bool", index, self.const(body, 0, "i32"))
        return self.emit(body, "logical_or", "bool", unset, better)

    def reserve_materialized(self, node):
        if node not in self.materialized:
            storage = ('f32' if node.dtype.value in {'f16', 'bf16'} else node.dtype.value) if node.dtype.floating else 'i32'
            size = math.prod(node.shape) * (8 if storage == 'f64' else 4)
            # Keep scalar control slots distinct from reusable tensor storage.
            pinned = self.schedule.workspace_reuse and node.shape == ()
            self.materialized[node] = (self.reserve_workspace(size, pinned=pinned), storage)

    def copy_to_materialized(self, source, destination):
        count = math.prod(destination.shape)
        if not count: return []
        body, iv = [], self.value('i64')
        indices = self.unravel(destination.shape, iv, body)
        value = self.expression(source, indices, body, {})
        self.materialized_store(destination, indices, value, body)
        return [self.workspace_begin(destination), Instruction('for', attrs={'iv': iv, 'extent': count}, body=body)]

    def update_materialized(self, source, destination, *, inplace=False):
        from .conditional_destinations import completed_copy
        if completed_copy(self, source, destination):
            return []
        body = self.copy_to_materialized(source, destination)
        if inplace and body:
            # The old contents remain live until each coordinate is consumed.
            # A copy may first compute independent retained operands. Preserve
            # their lifetime markers and replace only the destination's marker.
            slot = self.materialized[destination][0]
            touch = Instruction('workspace_touch', attrs={'buffers': (slot,)})
            for index, ins in enumerate(body):
                if ins.op == 'workspace_begin' and ins.attrs.get('buffer') == slot:
                    body[index] = touch
                    break
            else:
                body.insert(0, touch)
        return body

    def update_materialized_group(self, sources, destinations, *, inplace=True):
        shape = destinations[0].shape
        nested, iv, cache = [], self.value('i64'), {}
        indices = self.unravel(shape, iv, nested)
        values = [self.expression(source, indices, nested, cache) for source in sources]
        for destination, value in zip(destinations, values):
            self.materialized_store(destination, indices, value, nested)
        bases = tuple(self.materialized[destination][0] for destination in destinations)
        markers = ([Instruction('workspace_touch', attrs={'buffers': bases})] if inplace else
                   [self.workspace_begin(destination) for destination in destinations])
        return markers + [Instruction('for', attrs={'iv': iv, 'extent': math.prod(shape)}, body=nested)]

    def loop_updates(self, region, moving, following, inplace, groups):
        from .loop_state import independent_double_groups
        extra = independent_double_groups(self, region, moving, following, inplace, groups)
        grouped = {i: group for group in groups for i in group}
        grouped.update({i: group for group in extra for i in group})
        body = []
        for i in moving:
            if i not in grouped:
                body += self.update_materialized(region.outputs[i], following[i], inplace=i in inplace)
            elif i == grouped[i][0]:
                group = grouped[i]
                options = {} if all(j in inplace for j in group) else {'inplace': False}
                sources = tuple(region.outputs[j] for j in group)
                destinations = tuple(following[j] for j in group)
                if group in extra:
                    from .paired_states import pointwise_updates
                    paired = pointwise_updates(self, sources, destinations)
                    body += (Lowerer.update_materialized_group(self, sources, destinations)
                             if paired is None else paired)
                else:
                    body += self.update_materialized_group(sources, destinations, **options)
        return body

    def reuse_capture(self, parameter, source, *, scalar=False):
        """Forward private flat views only when the omitted copy preserves bits."""
        origin = source
        while origin not in self.materialized:
            if origin.op == 'reshape':
                origin = origin.args[0]
            elif origin.op == 'after' and self.completed_capture_effect(origin.args[0]):
                origin = origin.args[1]
            else:
                return False
        storage = self.materialized[origin]
        if storage[1] != source.dtype.value:
            if (storage[1] != 'f32' or source.dtype.value not in {'f16', 'bf16'}
                    or getattr(self, '_canonical_capture_storage', {}).get(storage) != source.dtype):
                return False
        if storage[1] in {'f16', 'bf16'} and (scalar or not getattr(self, 'region_vectorize', False)
                                            or math.prod(parameter.shape) == 1):
            return False
        self.materialized[parameter] = storage
        return True

    def completed_capture_effect(self, token):
        # Region effect parameters may live in scalar workspace rather than
        # SSA. Their incoming value was initialized before this region runs.
        if token in self.materialized and token not in self.filling_materialized:
            return True
        if token in self.region_values or token.op in {'constant', 'memory_anchor'}:
            return True
        if token.op == 'memory_token':
            return token.args[0] in self.materialized or token.args[0] in self.region_values
        return token.op == 'after' and all(self.completed_capture_effect(a) for a in token.args)

    def register_loop_states(self, region, current, moving, condition=None, *, max_trips=None):
        return None

    def loop_body(self, node):
        from .control_flow import loop_key, loop_region
        key = loop_key(node)
        if key not in self.loop_bodies:
            from .loop_index_capture import restore_indices
            self.loop_bodies[key] = restore_indices(node, loop_region(node))
        return self.loop_bodies[key]

    @track_loop_completion
    @scoped_region
    @scoped_reference_ranges
    def lower_loop(self, node):
        from .control_flow import loop_key, loop_region
        from .ir import input_tensor
        from .loop_state import state_plan, live_state_plan, inplace_state_plan, fused_state_plan
        from .source_memory import is_reference
        key = loop_key(node)
        if key in self.loop_states:
            self.materialized[node] = self.materialized[self.loop_states[key][node.attr('output_index')]]
            return []
        region, count = self.loop_body(node), node.attr('state_count')
        leaders, moving = state_plan(region, node.args[1:count + 1])
        observed = self.loop_result_uses.get(('loop_result', key), range(count))
        live, nodes = live_state_plan(region, leaders, observed)
        moving = tuple(i for i in moving if i in live)
        inplace = inplace_state_plan(region, leaders, live, moving)
        from .scatter_updates import inplace_states
        from .indexed_reuse import indexed_update_values
        inplace |= inplace_states(region, leaders, moving,
            snapshots=indexed_update_values(region.nodes, self.lanes if self.region_vectorize else 1))
        groups = fused_state_plan(region, leaders, live, moving)
        inplace |= frozenset(i for group in groups for i in group)
        from . import nested_state
        handoff = nested_state.plan(self, region, leaders, live, moving)
        borrowed = nested_state.borrow(self, key, node.args[1:count + 1], inplace, moving)
        if handoff is not None:
            inplace |= handoff[1]
        retained = set(nodes)
        parameters = {n.attr('name'): n for n in region.inputs if n in retained}
        current, following, body = [], [], []
        bound = self.cast(body, self.expression(node.args[0], (), body, {}), 'i64')
        from .loop_capture_entry import origin as capture_origin
        entry_origin = capture_origin(node)
        for i, initial in enumerate(node.args[1:]):
            name = f'state_{i}' if i < count else f'capture_{i - count}'
            if i >= count and name not in parameters: continue
            if i < count and leaders[i] not in live:
                current.append(None)
                following.append(None)
                continue
            if i < count and leaders[i] != i:
                slot = current[leaders[i]]
                if name in parameters: self.materialized[parameters[name]] = self.materialized[slot]
                current.append(slot)
                following.append(following[leaders[i]])
                continue
            if is_reference(initial):
                bind_reference(self, parameters[name], initial)
                continue
            if i >= count and self.reuse_capture(parameters[name], initial):
                continue
            slot = parameters.get(name, input_tensor(name, initial.shape, initial.dtype))
            if i in borrowed:
                self.materialized[slot] = borrowed[i]
                body.append(Instruction('workspace_touch', attrs={'buffers': (borrowed[i][0],),
                    'nested_state_handoff': True}))
            else:
                self.reserve_materialized(slot)
                if i >= count:
                    from .loop_capture_entry import lower as copy_capture
                    body += copy_capture(self, initial, slot, bound, origin=entry_origin)
                else:
                    prefix = None
                    if (initial.op == 'div' and initial.dtype.value in ('f32', 'f64')
                            and len(initial.shape) == 1 and node.args[0].op == 'constant'
                            and all(arg.op == 'input' or (arg.op == 'reshape'
                                and arg.args[0].op == 'input') for arg in initial.args)):
                        from .seed_window import seed_prefix
                        prefix = seed_prefix(region, i, node.args[0].attr('value'))
                    if prefix is None:
                        body += self.copy_to_materialized(initial, slot)
                    else:
                        # Keep the whole private buffer defined if later materialization copies it.
                        body.append(self.workspace_begin(slot))
                        for begin, end in ((0, prefix), (prefix, initial.shape[0])):
                            if begin == end:
                                continue
                            step = self.value('i64')
                            part = []
                            index = self.emit(part, 'add', 'i64', step, self.const(part, begin))
                            value = (self.expression(initial, (index,), part, {}) if begin == 0 and prefix
                                     else self.const(part, 0, initial.dtype.value))
                            self.materialized_store(slot, (index,), value, part)
                            body.append(Instruction('for', attrs={'iv': step, 'extent': end-begin}, body=part))
            if i < count:
                current.append(slot)
                next_slot = None
                if i in inplace:
                    next_slot = slot
                elif i in moving:
                    next_slot = input_tensor(f'next_{i}', initial.shape, initial.dtype)
                    self.reserve_materialized(next_slot)
                following.append(next_slot)
        self.loop_states[key] = tuple(current)
        self.materialized[node] = self.materialized[current[node.attr('output_index')]]
        max_trips = node.args[0].attr('value') if node.args[0].op == 'constant' else None
        if (max_trips is not None and handoff is None and not borrowed
                and tuple(moving) == tuple(range(count)) and entry_origin is None):
            from .lane_updates import lower as lower_lane_updates
            updates = lower_lane_updates(self, region, current, max_trips, bound)
            if updates is not None:
                return body + updates
        registers = self.register_loop_states(region, current, moving, max_trips=max_trips)
        memory_moving = tuple(i for i in moving if registers is None or i not in registers.states)
        if registers is not None:
            body += registers.begin(self, bound)
        nested, iteration = [], self.value('i64')
        active_current = tuple(current[i] for i in memory_moving if i not in inplace)
        active_following = tuple(following[i] for i in memory_moving if i not in inplace)
        rotating = self.region_state_rotation and any(math.prod(s.shape) > 1 for s in active_current)
        if rotating:
            self.rotate_states(active_current, active_following, self.iteration_phase(nested, iteration))
        if 'iteration' in parameters:
            self.region_values[parameters['iteration']] = self.cast(nested, iteration, 'i32')
        once = self.loop_invariants(nodes, leaders, moving, max_trips=max_trips)
        first = self.emit(nested, 'eq', 'bool', iteration, self.const(nested, 0, 'i64')) if once else None
        destinations = {region.outputs[i]: following[i] for i in memory_moving if i not in inplace}
        with nested_state.targets(self, handoff, current):
            nested += self.materialize_nodes(nodes, once=once, first=first,
                outputs=tuple(region.outputs[i] for i in sorted(live)),
                destinations=destinations, inplace_destinations={region.outputs[i]: following[i]
                    for i in memory_moving if i in inplace})
        nested += self.loop_updates(region, memory_moving, following, inplace, groups)
        for source, slot in zip(active_following, active_current):
            if not rotating or math.prod(slot.shape) <= 1: nested += self.copy_to_materialized(source, slot)
        extent = registers.loop_extent(self, nodes, live, bound, body) if registers is not None else bound
        loop_attrs = {'iv': iteration, 'extent': extent}
        # Interleave loads from adjacent iterations of indexed recurrences while
        # preserving the original order of updates to every accumulator.
        from .paired_states import uses_indirect_fma
        if (max_trips is None or max_trips >= 4) and uses_indirect_fma(nested):
            loop_attrs['unroll_count'] = 4
        if entry_origin is not None:
            loop_attrs['capture_entry_origin'] = entry_origin
        if extent is not bound:
            loop_attrs['folded_integer_loop'] = True
        body.append(Instruction('for', attrs=loop_attrs, body=nested))
        if rotating:
            self.rotate_states(active_current, active_following, self.iteration_phase(body, bound))
        if registers is not None:
            body += registers.finish(self)
        return body

    def note_loop_results(self, nodes):
        from .control_flow import loop_key, while_key
        keys = {'loop_result': loop_key, 'while_result': while_key}
        for node in nodes:
            key_for = keys.get(node.op)
            if key_for is not None:
                key = node.op, key_for(node)
                self.loop_result_uses.setdefault(key, set()).add(node.attr('output_index'))

    def loop_invariants(self, nodes, leaders, moving, *, max_trips=None):
        from .loop_invariants import invariant_materializations, pointwise_candidates
        from .reduction_reuse import reused_reductions
        candidates = reused_reductions(nodes) | frozenset(n for n in nodes if n.op == 'cumsum')
        candidates |= pointwise_candidates(nodes, leaders, moving, self.materialized, max_trips=max_trips)
        return invariant_materializations(nodes, leaders, moving, candidates)

    def order_block_nodes(self, nodes, outputs):
        nodes = tuple(nodes)
        plan = getattr(self, 'block_plan', None)
        if plan is None or getattr(self, 'active_block_region', None) is not None:
            return nodes
        from .block_planner import plan_nodes
        region = plan_nodes(nodes, outputs, plan.resources, self.schedule, plan.policy)
        self.planned_block_regions.append(region.to_dict())
        present = set(nodes)
        return tuple(region.region.values[i].node for i in region.order
                     if region.region.values[i].node in present)

    @scoped_read_snapshots
    @track_destinations
    def materialize_nodes(self, nodes, *, once=(), first=None, available=(), force=(), outputs=(),
                          destinations=(), inplace_destinations=()):
        nodes = self.order_block_nodes(nodes, outputs)
        from .reduction_reuse import reused_reductions
        from .matrix_reuse import reused_matrix_products
        from .indexed_reuse import reused_indexed_values
        self.note_loop_results(nodes)
        reductions = reused_reductions(nodes) | reused_matrix_products(nodes) | reused_indexed_values(nodes) | frozenset(force)
        if inplace_destinations:
            from .indexed_reuse import indexed_update_values
            reductions |= indexed_update_values(nodes, 1)
        result = []
        for node in nodes:
            if node in available:
                continue
            body = result
            if node in once:
                body = []
                result.append(Instruction('if', args=(first,), body=body))
                if node.op in {'exp', 'log', 'tanh', 'sin', 'cos', 'pow'}:
                    self.reserve_materialized(node)
                    body += self.copy_to_materialized(replace(node), node)
                    continue
            if node.op.startswith('memory_') and node.op not in {'memory_token', 'memory_anchor'}:
                body += self.lower_memory(node)
                continue
            if node.op == 'assertion':
                body += self.lower_assertion(node)
                continue
            if node.op in {'order_values', 'order_indices'}:
                from .ordering import lower_order
                body += lower_order(self, node)
                continue
            if node.op == 'while_result':
                body += self.lower_while(node)
                continue
            if node.op == 'loop_result':
                body += self.lower_loop(node)
                continue
            if node.op == 'conditional_result':
                from .conditional_destinations import lower as lower_conditional
                body += lower_conditional(self, node, destinations)
                continue
            if node in reductions:
                self.reserve_materialized(node)
                # Preserve ordered arithmetic; only reuse its typed result.
                body += self.copy_to_materialized(replace(node), node)
                continue
            if node.op not in {"scatter", "cumsum"}: continue
            self.reserve_materialized(node)
            body += self.scalar_scatter(node) if node.op == "scatter" else self.scalar_scan(node)
        return result

    @reuse_read_snapshot
    def lower_memory(self, node):
        from .source_memory import memory_instruction, STORE_OPERATIONS
        if dict(node.attrs).get('masked', False): return self.lower_masked_memory(node)
        body = []
        self.expression(node.args[0], (), body, {})
        index = self.cast(body, self.expression(node.args[2], (), body, {}), 'i64')
        values = tuple(self.expression(arg, (), body, {}) for arg in node.args[3:])
        operation = node.op.removeprefix('memory_')
        result = None if operation in STORE_OPERATIONS else self.value(node.dtype.value)
        buffer, index = lower_address(self, node.args[1], index, body)
        body.append(memory_instruction(operation, index, *values, result=result,
                    buffer=buffer, **dict(node.attrs)))
        self.region_values[node] = self.const(body, 0, 'i32') if result is None else result
        return body

    def lower_masked_memory(self, node):
        from .source_memory import memory_instruction, memory_shape, STORE_OPERATIONS
        body = []
        self.expression(node.args[0], (), body, {})
        shape = memory_shape(node.args[2:])
        operation = node.op.removeprefix('memory_')
        if operation not in STORE_OPERATIONS:
            self.reserve_materialized(node)
            body.append(self.workspace_begin(node))
        lane, step, active_body = self.value('i64'), [], []
        coordinates = self.unravel(shape, lane, step)
        def operand(value, output):
            return self.expression(value, self.broadcast_indices(output, coordinates, value.shape), output, {})
        mask = operand(node.args[-2], step)
        index = self.cast(active_body, operand(node.args[2], active_body), 'i64')
        values = tuple(operand(value, active_body) for value in node.args[3:-2])
        old = None if operation in STORE_OPERATIONS else self.value(node.dtype.value)
        attrs = {key: value for key, value in node.attrs if key != 'masked'}
        buffer, index = lower_address(self, node.args[1], index, active_body)
        active_body.append(memory_instruction(operation, index, *values, result=old,
                                             buffer=buffer, **attrs))
        if operation in STORE_OPERATIONS:
            step.append(Instruction('if', args=(mask,), body=active_body))
            self.region_values[node] = self.const(body, 0, 'i32')
        else:
            fallback, result = operand(node.args[-1], step), self.value(node.dtype.value)
            step.append(Instruction('if_value', result, (mask, old, fallback), body=active_body))
            self.materialized_store(node, coordinates, result, step)
        body.append(Instruction('for', attrs={'iv': lane, 'extent': math.prod(shape)}, body=step))
        return body

    def lower_assertion(self, node):
        from .assertions import assertion_status
        body = []
        self.expression(node.args[0], (), body, {})
        predicate = self.expression(node.args[1], (), body, {})
        body.append(Instruction('check', args=(predicate,), attrs={
            'status': assertion_status(node.attr('message'), node.attr('location'))}))
        self.region_values[node] = self.const(body, 0, 'i32')
        return body

    @scoped_region
    @scoped_reference_ranges
    def lower_while(self, node):
        from .control_flow import while_key, regions
        from .ir import input_tensor, Kernel
        from .loop_state import state_plan, live_state_plan, inplace_state_plan, fused_state_plan
        from .source_memory import is_reference
        key = while_key(node)
        if key in self.while_states:
            self.materialized[node] = self.materialized[self.while_states[key][node.attr('output_index')]]
            return []
        if self.region_vectorize and self.schedule.matrix_engine == 'sve':
            from .loop_body_tiles import split_while
            tiled = split_while(node, self.lanes)
            if tiled is not None:
                graph = Kernel('tiled_loop', tiled)
                instructions = self.materialize_nodes(graph.nodes, outputs=graph.outputs)
                for value in tiled:
                    if value not in self.materialized:
                        self.reserve_materialized(value)
                        instructions += self.copy_to_materialized(replace(value), value)
                self.while_states[key] = tiled
                self.materialized[node] = self.materialized[tiled[node.attr('output_index')]]
                return instructions
        condition, region = (value for _, value in regions(node))
        if self.region_vectorize and self.schedule.matrix_engine == 'sve':
            from .loop_inactive import specialize
            region = specialize(region, condition=condition)
        count = node.attr('state_count')
        if self.region_vectorize and self.schedule.matrix_engine == 'sve':
            from .loop_condition_tiles import predicate_condition
            condition = predicate_condition(condition, region, node.args[:count])
        leaders, moving = state_plan(region, node.args[:count])
        observed = self.loop_result_uses.get(('while_result', key), range(count))
        live, nodes = live_state_plan(region, leaders, observed, condition)
        moving = tuple(i for i in moving if i in live)
        inplace = inplace_state_plan(region, leaders, live, moving)
        groups = fused_state_plan(region, leaders, live, moving)
        inplace |= frozenset(i for group in groups for i in group)
        retained = set(nodes)
        body_inputs = tuple(p for p in region.inputs if p in retained)
        parameters = {p.attr('name') for p in (*condition.inputs, *body_inputs)}
        bindings, current, following, body = {}, [], [], []
        for i, initial in enumerate(node.args):
            name = f'state_{i}' if i < count else f'capture_{i - count}'
            if i >= count and name not in parameters: continue
            if i < count and leaders[i] not in live:
                current.append(None)
                following.append(None)
                continue
            if i < count and leaders[i] != i:
                bindings[name] = current[leaders[i]]
                current.append(current[leaders[i]])
                following.append(following[leaders[i]])
                continue
            if is_reference(initial):
                for block in (condition, region):
                    for parameter in block.inputs:
                        if parameter.attr('name') == name:
                            bind_reference(self, parameter, initial)
                continue
            slot = input_tensor(name, initial.shape, initial.dtype)
            if i >= count and self.reuse_capture(slot, initial):
                bindings[name] = slot
                continue
            self.reserve_materialized(slot)
            body += self.copy_to_materialized(initial, slot)
            bindings[name] = slot
            if i < count:
                current.append(slot)
                next_slot = None
                if i in inplace:
                    next_slot = slot
                elif i in moving:
                    next_slot = input_tensor(f'while_next_{i}', initial.shape, initial.dtype)
                    self.reserve_materialized(next_slot)
                following.append(next_slot)
        for block_inputs in (condition.inputs, body_inputs):
            for parameter in block_inputs:
                if parameter.op == 'buffer_input': continue
                self.materialized[parameter] = self.materialized[bindings[parameter.attr('name')]]
        from .range_fold import prefix as range_fold_prefix
        body += range_fold_prefix(self, node, condition, region, bindings, current)
        self.while_states[key] = tuple(current)
        self.materialized[node] = self.materialized[current[node.attr('output_index')]]
        registers = self.register_loop_states(region, current, moving, condition)
        memory_moving = tuple(i for i in moving if registers is None or i not in registers.states)
        if registers is not None:
            body += registers.begin(self)
        active_current = tuple(current[i] for i in memory_moving if i not in inplace)
        active_following = tuple(following[i] for i in memory_moving if i not in inplace)
        rotating = self.region_state_rotation and any(math.prod(s.shape) > 1 for s in active_current)
        phase = self.value('bool') if rotating else None
        if phase is not None: self.rotate_states(active_current, active_following, phase)
        from .condition_reuse import shared_condition_values, condition_materializations
        from .loop_invariants import invariant_materializations
        shared = shared_condition_values(condition.nodes, nodes, self.materialized)
        force = condition_materializations(condition.nodes, shared)
        condition_once = self.loop_invariants(condition.nodes, leaders, moving)
        condition_once |= invariant_materializations(condition.nodes, leaders, moving, force)
        once = self.loop_invariants(nodes, leaders, moving)
        nested, first, ready = [], None, None
        if condition_once:
            from .ir import as_tensor
            ready = input_tensor('while_first_iteration', (), 'bool')
            self.reserve_materialized(ready)
            body += self.copy_to_materialized(as_tensor(True, 'bool'), ready)
            first = self.expression(ready, (), nested, {})
        nested += self.materialize_nodes(condition.nodes, once=condition_once, first=first, force=force,
                                         outputs=condition.outputs)
        predicate = self.expression(condition.outputs[0], (), nested, {})
        condition_count = len(nested)
        available = {target: source for target, source in shared.items() if source in self.materialized}
        for target, source in available.items():
            self.materialized[target] = self.materialized[source]
        once = frozenset(once).difference(available)
        if once and first is None:
            from .ir import as_tensor
            ready = input_tensor('while_first_iteration', (), 'bool')
            self.reserve_materialized(ready)
            body += self.copy_to_materialized(as_tensor(True, 'bool'), ready)
            first = self.expression(ready, (), nested, {})
        destinations = {region.outputs[i]: following[i] for i in memory_moving if i not in inplace}
        nested += self.materialize_nodes(nodes, once=once, first=first, available=available, outputs=region.outputs,
            destinations=destinations, inplace_destinations={region.outputs[i]: following[i]
                for i in memory_moving if i in inplace})
        if condition_once or once:
            nested += self.copy_to_materialized(as_tensor(False, 'bool'), ready)
        nested += self.loop_updates(region, memory_moving, following, inplace, groups)
        for source, slot in zip(active_following, active_current):
            if phase is None or math.prod(slot.shape) <= 1: nested += self.copy_to_materialized(source, slot)
        attrs = {'condition_count': condition_count}
        if phase is not None: attrs['phase'] = phase
        body.append(Instruction('while', args=(predicate,), attrs=attrs, body=nested))
        if registers is not None:
            body += registers.finish(self)
        return body

    @scoped_region
    @scoped_reference_ranges
    def lower_conditional(self, node):
        from .control_flow import conditional_key, regions
        from .ir import input_tensor
        key = conditional_key(node)
        if key in self.conditional_states:
            self.materialized[node] = self.materialized[self.conditional_states[key][node.attr('output_index')]]
            return []
        branches = regions(node)
        from .conditional_destinations import resolve, completed_copy
        targets = resolve(self, node)
        outputs = tuple(targets[i] if i in targets else input_tensor(f'branch_output_{i}', n.shape, n.dtype)
                        for i, n in enumerate(branches[0][1].outputs))
        for slot in outputs: self.reserve_materialized(slot)
        self.conditional_states[key] = outputs
        self.materialized[node] = self.materialized[outputs[node.attr('output_index')]]
        body = []
        predicate = self.expression(node.args[0], (), body, {})
        captures = {f'capture_{i}': value for i, value in enumerate(node.args[1:])}
        branch_bodies = []
        for _, branch in branches:
            nested = []
            for parameter in branch.inputs:
                source = captures[parameter.attr('name')]
                if parameter.op == 'buffer_input':
                    bind_reference(self, parameter, source)
                    continue
                if self.reuse_capture(parameter, source, scalar=True):
                    continue
                self.reserve_materialized(parameter)
                from .conditional_captures import lower as copy_capture
                nested += copy_capture(self, source, parameter)
            nested += self.materialize_nodes(branch.nodes, outputs=branch.outputs,
                                             destinations=dict(zip(branch.outputs, outputs)))
            for result, slot in zip(branch.outputs, outputs):
                if not completed_copy(self, result, slot):
                    nested += self.copy_to_materialized(result, slot)
            branch_bodies.append(nested)
        yes, no = branch_bodies
        body.append(Instruction('if_values', args=(predicate,),
                                attrs={'results': (), 'then_count': len(yes)}, body=yes + no))
        return body

    def lower(self):
        if not any(math.prod(node.shape) for node in self.kernel.outputs) and not any(
                n.op == 'assertion' or n.op.startswith('memory_') for n in self.kernel.semantic_nodes):
            return self.make_program([], workspace_bytes=0)
        body = self.materialize_nodes(self.kernel.nodes, outputs=self.kernel.outputs)
        from .output_fusion import root_output_groups as output_groups
        for group in output_groups(self.kernel.outputs, self.materialized):
            node = group[0][1]
            nested = []
            iv = self.value("i64")
            count = math.prod(node.shape)
            if count == 0:
                continue
            indices = []
            remaining = iv
            for dim in reversed(node.shape):
                divisor = self.const(nested, dim)
                indices.append(self.emit(nested, "rem", "i64", remaining, divisor))
                remaining = self.emit(nested, "idiv", "i64", remaining, divisor)
            cache = {}
            for output_id, node in group:
                value = self.expression(node, tuple(reversed(indices)), nested, cache)
                nested.append(Instruction("store", args=(iv, value), attrs={"output": output_id}))
            body.append(Instruction("for", attrs={"iv": iv, "extent": count}, body=nested))
        return self.make_program(body)


@diagnose('lowering')
def lower(kernel, schedule=None):
    from .transforms import common_subexpressions
    from .scalar_matmul import RegisterLowerer, eligible
    kernel, schedule = common_subexpressions(kernel), schedule or Schedule()
    lowerer = RegisterLowerer if eligible(kernel, schedule) else Lowerer
    return lowerer(kernel, schedule).lower()
