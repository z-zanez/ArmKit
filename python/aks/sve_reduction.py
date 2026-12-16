"""Composable FP32 reductions and typed SVE vector expressions."""

import math
from dataclasses import replace

from .arm import ArmVectorLowerer
from .lowering import Instruction, Lowerer, reduction_identity
from .sve_scatter import SVEScatterMixin
from .sve_indexed import SVEIndexedMixin
from .indexing import index_map
from .diagnostics import diagnose, diagnostic_scope
from .integer import INTEGER_OPS, lower_integer
from .scatter_updates import track_destinations
from .snapshot_reuse import scoped as scoped_read_snapshots
from .predicate_bounds import scoped as scoped_predicate_bounds, recorded as record_predicate_bounds
from .region_schedule import scoped_region
from .scatter_updates import track_loop_completion
from .sve_pow import binary_exponent
from .reference_ranges import scoped as scoped_reference_ranges


_OUTPUT_STORES = {'f16': 'arm_store_half', 'bf16': 'arm_store_bfloat', 'f32': 'arm_store',
                  'i32': 'arm_store_i32', 'i8': 'arm_store_byte', 'u8': 'arm_store_byte', 'bool': 'arm_store_bool'}


def _fold_exact_products(body, outputs, *, streaming=False):
    """Contract a single-use product only when its FP32 rounding is redundant."""
    from collections import Counter
    from .lowering import iter_values
    from .vector_phases import walk
    definitions = {op.result: op for op in body if op.result is not None}

    def masked_bits(value):
        op = definitions.get(value)
        if not op:
            return None
        if op.op == 'arm_zip_i32':
            parts = [masked_bits(x) for x in op.args]
            return max(parts) if all(x is not None for x in parts) else None
        if op.op == 'arm_integer_bit_and':
            mask = definitions.get(op.args[-1])
            if mask and mask.op == 'arm_splat_i32':
                literal = definitions.get(mask.args[0])
                if literal and literal.op == 'constant' and literal.attrs['value'] >= 0:
                    return literal.attrs['value'].bit_length()
        return None

    def precision(value):
        op = definitions.get(value)
        if op and op.op == 'arm_broadcast_half':
            return 11
        if op and op.op == 'arm_splat':
            scalar = definitions.get(op.args[0])
            if scalar and scalar.op == 'cast' and scalar.args[0].dtype == 'f16':
                return 11
        if op and op.op == 'arm_cast' and op.attrs.get('target') == 'f32':
            source = op.attrs.get('source')
            if source in ('u8', 'i8'):
                return 8
            if source == 'i32':
                return masked_bits(op.args[-1])
        return None

    # All finite products of these operands fit the FP32 exponent range.
    # In particular, a widened binary16 times a 13-bit field is exact.
    uses = Counter(outputs)
    for ins in walk(body):
        uses.update(iter_values((ins.args, ins.attrs)))
    remove = set()
    for op in body:
        if op.op not in ('arm_add', 'arm_sub'):
            continue
        pg, left, right = op.args
        mul = definitions.get(left)
        if not mul or mul.op != 'arm_mul' or mul.args[0] != pg:
            continue
        bits = [precision(x) for x in mul.args[1:]]
        if None in bits or sum(bits) > 24 or uses[left] != 1:
            continue
        op.op = 'arm_fma' if op.op == 'arm_add' else 'arm_product_sub'
        if streaming:
            op.attrs['streaming'] = True
        op.args = (pg, right, *mul.args[1:])
        remove.add(left)
    body[:] = [i for i in body if i.result not in remove]


def _vector_gather_supported(node):
    return (node.dtype.value in {'f32', 'f16', 'bf16', 'i32', 'i8', 'u8', 'bool'}
            and not (node.dtype.value in {'f16', 'bf16'} and node.args[0].shape[0] == 0))


def _chunk_shift(driver, offset, chunk):
    """Prove a periodic shift count constant over all lanes in a full vector."""
    if not chunk or len(offset.shape) != 1 or offset.dtype.value != 'i32':
        return None
    from .grid_intervals import Bounds
    from .reference_ranges import interval
    phase = offset
    while phase.op in ('mul', 'add', 'sub', 'floor_div'):
        if phase.args[1].op != 'constant' or phase.args[1].shape:
            return None
        phase = phase.args[0]
    if phase.op != 'modulo':
        return None
    seq, divisor = phase.args
    if (seq.op != 'arange' or seq.attr('start') != 0 or seq.attr('step') != 1
            or seq.shape[0] > 2**31 or divisor.op != 'constant' or divisor.shape
            or divisor.attr('value') <= 0 or chunk[1] % divisor.attr('value')):
        return None
    span = Bounds(chunk[2], chunk[2] + driver.lanes - 1)
    count = interval(offset, {}, {seq: span})
    if count is not None and count.low == count.high:
        return count.low % 32
    return None


def unit_reshape_axes(source, output):
    source_axes = tuple(i for i, size in enumerate(source) if size != 1)
    output_axes = tuple(i for i, size in enumerate(output) if size != 1)
    if tuple(source[i] for i in source_axes) != tuple(output[i] for i in output_axes):
        return None
    return dict(zip(source_axes, output_axes))


class SVEReductionLowerer(SVEIndexedMixin, SVEScatterMixin, ArmVectorLowerer):
    @track_loop_completion
    @scoped_region
    @scoped_reference_ranges
    def lower_loop(self, node):
        from .sve_indexed_pairs import lower
        result = lower(self, node)
        if result is not None:
            return result
        from .sve_stream_captures import bind_stream_inputs
        with bind_stream_inputs(self, node):
            return super().lower_loop(node)

    def reuse_capture(self, parameter, source, *, scalar=False):
        if parameter in getattr(self, '_stream_captures', ()):
            return True
        reused = super().reuse_capture(parameter, source, scalar=scalar)
        if reused:
            from .predicate_bounds import alias
            alias(self, source, parameter)
        return reused

    def lower_masked_memory(self, node):
        from .sve_reference import lower_read, lower_write
        result = lower_write(self, node) if node.op == 'memory_write' else lower_read(self, node)
        return super().lower_masked_memory(node) if result is None else result

    def __init__(self, kernel, schedule, target):
        target.require("sve")
        if target.sve_bits is None:
            raise ValueError("SVE reductions require a verified vector length")
        super().__init__(kernel, schedule, target.sve_bits // 32)
        self.target = target
        bm, bn, bk = schedule.tile
        if bm not in (1, 2, 4, 8) or bn % self.lanes or not 1 <= bn // self.lanes <= 4 or bk != 1:
            raise ValueError("SVE reductions require 1/2/4/8 rows, 1-4 column vectors and K tile 1")
        if schedule.threads != 1 or schedule.memory != "caller":
            raise NotImplementedError("SVE reduction task/memory runtime is not implemented")
        from .scoped_math import product_sum
        if schedule.math_mode != "strict" and not product_sum(kernel):
            raise NotImplementedError("reduction reordering and relaxed extrema semantics require a separate policy")
        if schedule.pair_scale_groups:
            raise ValueError("scale-group pairing requires block-scaled INT8 matmul")
        allowed = {"input", "constant", "arange", "transpose", "add", "sub", "mul", "div", "lt", "gt", "le", "ge", "eq", "ne",
                   "select", "sqrt", "abs", "exp", "log", "tanh", "sum", "max", "min", "cumsum", "loop_result", "conditional_result", "while_result", "cast", "gather", "scatter", "reshape", "broadcast_to", "index",
                   "logical_and", "logical_or", "logical_xor", "logical_not", "argmax", "argmin", "order_values", "order_indices", "batched_matmul"}
        allowed |= INTEGER_OPS | {'floor', 'ceil', 'trunc', 'round_even', 'sin', 'cos', 'fma', 'bitcast', 'assertion', 'after', 'window', 'fold', 'shape_guard', 'take', 'segment_sum', 'bounds_check', 'axis_extent', 'axis_indices', 'constant_table'}
        allowed.add('pow')
        from .sve_mixed import eligible as mixed_eligible
        mixed = mixed_eligible(self.kernel)
        from .source_memory import MEMORY_OPS
        from .reference_views import VIEW_OPS
        allowed |= MEMORY_OPS | VIEW_OPS | {'buffer_input', 'memory_token', 'memory_anchor'}
        if any(node.op in {'matmul', 'batched_matmul'} for node in self.kernel.semantic_nodes):
            allowed.add('matmul')
            if bm * (bn // self.lanes) > 16:
                raise ValueError('SVE batched matmul allows at most 16 accumulator vectors')
        for node in self.kernel.semantic_nodes:
            with diagnostic_scope(node, 'lowering'):
                if node.op not in allowed or (node.dtype.value not in {"f16", "bf16", "f32", "bool", "i8", "u8", "i32"} and not (mixed and node.dtype.value == 'f64')):
                    raise NotImplementedError(f"SVE reduction expressions do not support {node.op}/{node.dtype.value}/{len(node.shape)}D")
                if node.op in ('exp', 'log', 'tanh') and node.dtype.value != 'f32':
                    raise NotImplementedError('SVE ' + node.op + ' currently requires explicit FP32 input/output')
        self.reductions = {}
        self.row_cache_values = {}
        self.output_coordinate_cache = {}
        self.filling_materialized = frozenset()
        for node in self.kernel.nodes:
            if node.op in {"sum", "max", "min", "scatter", "cumsum", "argmax", "argmin", "batched_matmul", "matmul"}:
                self.reserve_materialized(node)
                if node.op not in {"scatter", "cumsum", "matmul", "batched_matmul"}: self.reductions[node] = self.materialized[node][0] // 4

    def linear_offset(self, shape, indices, body, base=None):
        offset = self.const(body, 0) if base is None else self.workspace_base(body, base * 4, unit=4)
        for axis, index in enumerate(indices):
            stride = math.prod(shape[axis + 1:])
            offset = self.binary(body, "add", offset, self.binary(body, "mul", index, self.const(body, stride)))
        return offset

    def output_offset(self, shape, indices, body):
        offset = self.linear_offset(shape, indices, body)
        if self.schedule.output_layout == 'strided':
            self.output_coordinate_cache[offset] = (shape, tuple(indices))
        return offset

    def scalar_lanes(self, node, indices, axis, predicate, body):
        """Guard each source evaluation when a layout cannot use a vector load."""
        floating = node.dtype.floating
        scalar_type, vector_type = ("f32", "vf32") if floating else ("i32", "vi32")
        splat = "arm_splat" if floating else "arm_splat_i32"
        initial = self.emit(body, splat, vector_type, self.const(body, 0, scalar_type))
        inner, active_body = [], []
        lane, accumulator, result = self.value("i64"), self.value(vector_type), self.value(vector_type)
        chosen = self.emit(inner, "arm_lane_predicate", "vpred", predicate, lane)
        active = self.emit(inner, "arm_any", "bool", chosen)
        coordinates = list(indices)
        if axis >= 0:
            coordinates[axis] = self.binary(active_body, "add", coordinates[axis], lane)
        term = self.cast(active_body, self.expression(node, tuple(coordinates), active_body, {}), scalar_type)
        value = self.value(scalar_type)
        zero = self.const(inner, 0, scalar_type)
        inner.append(Instruction("if_value", value, (active, term, zero), body=active_body))
        vector = self.emit(inner, splat, vector_type, value)
        select = "arm_select" if floating else "arm_integer_select"
        update = self.emit(inner, select, vector_type, predicate, chosen, vector, accumulator)
        body.append(Instruction("reduce", result, (update,),
                    {"iv": lane, "acc": accumulator, "extent": self.lanes, "initial": initial}, inner))
        if node.dtype.value == "bool":
            result = self.emit(body, "arm_to_predicate", "vpred", predicate, result)
        return result

    def strided_materialized(self, node, indices, axis, predicate, body):
        """Gather a snapshot column without narrowing its byte address."""
        offset = self.materialized_offset(node, indices, body)
        lanes = self.emit(body, 'arm_index_i32', 'vi32',
                          self.const(body, 0, 'i32'), self.const(body, 1, 'i32'))
        floating = node.dtype.floating
        dtype = 'vpred' if node.dtype.value == 'bool' else ('vf32' if floating else 'vi32')
        if dtype == 'vpred':
            fallback = self.emit(body, 'arm_predicate', 'vpred', self.const(body, 0))
        else:
            fallback = self.emit(body, 'arm_splat' if floating else 'arm_splat_i32', dtype,
                                 self.const(body, 0, 'f32' if floating else 'i32'))
        stride = self.const(body, math.prod(node.shape[axis + 1:]))
        return self.emit(body, 'arm_gather', dtype, predicate, lanes, fallback, stride, offset,
                         dynamic_workspace=True, memory_storage=self.materialized[node][1],
                         storage=node.dtype.value, index_extent=self.lanes, non_unit_stride=True)

    @diagnose('lowering', argument=1)
    def vector_expression(self, node, indices, axis, predicate, body, cache):
        if node in self.row_cache_values:
            from .sve_row_cache import cached_vector
            return cached_vector(self, node, indices, axis, predicate, body, cache)
        if (node.op == 'modulo' and axis == 0 and node.dtype.value == 'i32'
                and node not in self.materialized and node not in self.region_values):
            sequence, period = node.args
            chunk = cache.get(('full_chunk', indices[0], predicate))
            if (chunk and sequence.op == 'arange' and sequence.attr('start') == 0
                    and sequence.attr('step') == 1 and sequence.shape[0] <= 2**31
                    and period.op == 'constant' and not period.shape and period.attr('value') > 0
                    and chunk[1] % period.attr('value') == 0):
                # For a complete vector, only its phase within the chunk varies.
                indices = (self.const(body, chunk[2] % period.attr('value')),)
        group_key = self.group_key(node, indices, axis)
        if group_key in cache:
            return cache[group_key]
        if axis >= 0 and node.shape[axis] == 1: axis = -1
        key = (node, tuple(0 if dim == 1 else index.name
                           for dim, index in zip(node.shape, indices)), axis)
        if key in cache: return cache[key]
        indices = tuple(self.const(body, 0) if dim == 1 else index for dim, index in zip(node.shape, indices))
        if (node.op == 'shift_right' and axis >= 0 and axis == len(node.shape)-1
                and node.dtype.value == 'i32' and node.args[0].shape == node.shape
                and node not in self.materialized and node not in self.region_values):
            amount = _chunk_shift(self, node.args[1], cache.get(('full_chunk', indices[-1], predicate)))
            if amount is not None:
                source = self.vector_expression(node.args[0], indices, axis, predicate, body, cache)
                cache[key] = (self.emit(body, 'arm_shift_right_i32', 'vi32', predicate, source, bits=amount)
                              if amount else source)
                return cache[key]
        if node in getattr(self, '_record_fields', ()):
            from .sve_record_stream import read
            cache[key] = read(self, self._record_fields[node], indices, axis, predicate, body)
            return cache[key]
        from .uniform_integer import lower as uniform_integer
        uniform = uniform_integer(self, node, body)
        if uniform is not None:
            cache[key] = uniform
            return uniform
        if node.op == 'bit_and' and node not in self.materialized and node not in self.region_values:
            from .reshape_vectors import paired_fields
            fields = paired_fields(self, node, indices, axis, predicate, body, cache)
            if fields is not None:
                cache[key] = fields
                return fields
        if node.op == 'select':
            from .select_math import lower as select_math
            selected = select_math(self, node, indices, axis, predicate, body, cache)
            if selected is not None:
                cache[key] = selected
                return selected
            from .private_select import lower
            selected = lower(self, node, indices, axis, predicate, body)
            if selected is not None:
                cache[key] = selected
                return selected
        from .sve_mixed import lower as mixed_expression
        mixed = mixed_expression(self, node, indices, axis, predicate, body, cache)
        if mixed is not None:
            cache[key] = mixed
            return mixed
        from .sve_lane_group import prime_lane_reads
        prime_lane_reads(self, node, indices, axis, predicate, body, cache)
        if node in getattr(self, 'filling_materialized', ()):
            from .consumer_materialization import fill_vector
            value = fill_vector(self, node, indices, axis, predicate, body, cache)
        elif node in self.region_values:
            floating = node.dtype.floating
            value = self.emit(body, 'arm_splat' if floating else 'arm_splat_i32',
                              'vf32' if floating else 'vi32', self.region_values[node])
        elif node.op in {'memory_token', 'memory_anchor'}:
            value = self.emit(body, 'arm_splat_i32', 'vi32', self.expression(node, (), body, {}))
        elif node.op == 'after' and node not in self.materialized:
            self.expression(node.args[0], (), body, {})
            from .sve_take import proven_take, row_take
            token, expression = node.args
            value = (row_take(self, expression, indices, axis, predicate, body, proven=True)
                     if proven_take(self, token, expression) else None)
            if value is None:
                value = self.vector_expression(expression, indices, axis, predicate, body, cache)
        elif node in self.materialized:
            from .conditional_captures import convert_private_load
            if self.materialized[node][1] in {'f16', 'bf16'}:
                from .compact_snapshot import load_vector
                value = load_vector(self, node, indices, axis, predicate, body)
                value = convert_private_load(self, node, predicate, value, body)
                cache[key] = value
                return value
            if axis >= 0 and math.prod(node.shape[axis + 1:]) != 1:
                value = self.strided_materialized(node, indices, axis, predicate, body)
                value = convert_private_load(self, node, predicate, value, body)
                cache[key] = value
                return value
            base, storage = self.materialized[node]
            offset = self.linear_offset(node.shape, indices, body, base // 4)
            integer = storage == "i32"
            value = self.emit(body, "arm_workspace_load_i32" if integer else "arm_workspace_load",
                              "vi32" if integer else "vf32", predicate, offset, splat=axis < 0)
            if node.dtype.value == "bool": value = self.emit(body, "arm_to_predicate", "vpred", predicate, value)
            value = convert_private_load(self, node, predicate, value, body)
        elif node.op == "input":
            value = self.load_view(node, indices, axis, predicate, body)
        elif node.op == 'arange':
            offset = self.binary(body, 'mul', indices[0], self.const(body, node.attr('step')))
            start = self.binary(body, 'add', offset, self.const(body, node.attr('start')))
            value = self.emit(body, 'arm_index_i32', 'vi32', self.cast(body, start, 'i32'),
                              self.const(body, node.attr('step') if axis == 0 else 0, 'i32'))
        elif node.op == 'axis_indices':
            value = self.emit(body,'arm_index_i32','vi32',self.cast(body,indices[0],'i32'),
                              self.const(body,1 if axis == 0 else 0,'i32'))
        elif node.op == 'axis_extent':
            value = self.emit(body,'arm_splat_i32','vi32',self.const(body,node.args[0].shape[node.attr('axis')],'i32'))
        elif node.op == "constant" or (node.op == 'constant_table' and node.shape == (1,)):
            literal = node.attr("value") if node.op == "constant" else node.attr("values")[0]
            if node.dtype.value == "bool":
                value = self.emit(body, "arm_predicate", "vpred", self.const(body, self.lanes if literal else 0))
            else:
                integer = not node.dtype.floating
                # A singleton immutable table has no lane-varying lookup.
                scalar = self.const(body, literal, node.dtype.value)
                scalar = self.cast(body, scalar, "i32" if integer else "f32")
                value = self.emit(body, "arm_splat_i32" if integer else "arm_splat",
                                  "vi32" if integer else "vf32",
                                  scalar)
        elif node.op == 'shape_guard':
            value = self.vector_expression(node.args[0],indices,axis,predicate,body,cache)
        elif node.op == 'constant_table' and node.shape[0]:
            integer = not node.dtype.floating
            dtype = 'vpred' if node.dtype.value == 'bool' else ('vi32' if integer else 'vf32')
            if axis < 0:
                scalar = self.cast(body, self.expression(node, indices, body, {}), 'i32' if integer else 'f32')
                value = self.emit(body, 'arm_splat_i32' if integer else 'arm_splat',
                                  'vi32' if integer else 'vf32', scalar)
                if node.dtype.value == 'bool':
                    value = self.emit(body, 'arm_to_predicate', 'vpred', predicate, value)
            else:
                from .constants import table_name
                lanes = self.emit(body, 'arm_index_i32', 'vi32',
                                  self.const(body, 0, 'i32'), self.const(body, 1, 'i32'))
                if node.dtype.value == 'bool':
                    fallback = self.emit(body, 'arm_predicate', 'vpred', self.const(body, 0))
                else:
                    fallback = self.emit(body, 'arm_splat_i32' if integer else 'arm_splat', dtype,
                                         self.const(body, 0, 'i32' if integer else 'f32'))
                value = self.emit(body, 'arm_gather', dtype, predicate, lanes, fallback,
                                  self.const(body, 1), indices[0], storage=node.dtype.value,
                                  table=table_name(node.dtype.value, node.attr('values')),
                                  affine_view=True, unit_stride=True, index_extent=self.lanes)
        elif node.op == 'take':
            from .sve_take import indexed_expression, indexed_input, materialized_take, row_take
            value = row_take(self, node, indices, axis, predicate, body)
            if value is None:
                value = indexed_input(self, node, indices, axis, predicate, body, cache)
            if value is None:
                value = materialized_take(self,node,indices,axis,predicate,body,cache)
            if value is None:
                value = indexed_expression(self, node, indices, axis, predicate, body, cache)
            if value is None:
                value = self.scalar_lanes(node,indices,axis,predicate,body)
        elif node.op == 'window':
            from .sve_window import lower as window
            value = window(self, node, indices, axis, predicate, body)
            if value is None:
                value = self.scalar_lanes(node, indices, axis, predicate, body)
        elif node.op == 'fold':
            from .sve_fold import lower as fold
            value = fold(self, node, indices, axis, predicate, body)
            if value is None:
                value = self.scalar_lanes(node, indices, axis, predicate, body)
        elif node.op in {'segment_sum','bounds_check','constant_table'}:
            value = self.scalar_lanes(node, indices, axis, predicate, body)
        elif node.op == "gather":
            from .sve_stream_captures import read as read_stream
            direct = read_stream(self, node, indices, axis, predicate, body)
            if direct is not None:
                cache[key] = direct
                return direct
            if not _vector_gather_supported(node):
                value = self.scalar_lanes(node, indices, axis, predicate, body)
                cache[key] = value
                return value
            source = node.args[0]
            while source.op == "transpose": source = source.args[0]
            extent = node.args[0].shape[0]
            origin = source
            while origin not in self.materialized:
                if origin.op == 'reshape':
                    origin = origin.args[0]
                elif origin.op == 'after' and self.completed_capture_effect(origin.args[0]):
                    origin = origin.args[1]
                else:
                    break
            if origin in self.materialized and source.dtype == origin.dtype:
                source = origin
            if source.op not in {'input', 'constant_table'} and source not in self.materialized:
                value = self.scalar_lanes(node, indices, axis, predicate, body)
                cache[key] = value
                return value
            args = []
            for position, arg in enumerate(node.args[1:]):
                shift = len(node.shape) - len(arg.shape)
                source_axis = axis - shift if axis >= shift else -1
                if (position == 2 and node.dtype.value in {'f16', 'bf16'}
                        and arg.op not in {'input', 'constant'}):
                    # Computed/materialized half fallbacks must retain each
                    # logical-format conversion of the preceding scalar path.
                    args.append(self.scalar_lanes(arg, indices[shift:], source_axis, predicate, body))
                else:
                    args.append(self.vector_expression(arg, indices[shift:], source_axis, predicate, body, cache))
            index, mask, fallback = args
            if extent == 0:
                value = fallback
            else:
                nonnegative = self.emit(body, "arm_integer_gt", "vpred", predicate, index,
                    self.emit(body, "arm_splat_i32", "vi32", self.const(body, -1, "i32")))
                valid = self.emit(body, "arm_logical_and", "vpred", predicate, mask, nonnegative)
                if extent < 2**31:
                    upper = self.emit(body, "arm_integer_lt", "vpred", predicate, index,
                        self.emit(body, "arm_splat_i32", "vi32", self.const(body, extent, "i32")))
                    valid = self.emit(body, "arm_logical_and", "vpred", predicate, valid, upper)
                while source.op == "transpose": source = source.args[0]
                if source in self.materialized:
                    from .private_contiguous import gather
                    direct = gather(self, node, source, indices, axis, valid, index, fallback, body)
                    if direct is not None:
                        cache[key] = direct
                        return direct
                if source in self.materialized:
                    base, storage = self.materialized[source]
                    attrs = {"workspace": base, "memory_storage": storage, "_workspace_base": base}
                    stride = self.const(body, 1)
                elif source.op == 'constant_table':
                    from .constants import table_name
                    attrs = {'table': table_name(source.dtype.value, source.attr('values')), 'index_extent': min(extent, 2**31)}
                    stride = self.const(body, 1)
                else:
                    leaf, axes = self.view(source)
                    stride = self.emit(body, "stride", "i64", slot=self.strides[leaf] + axes[0])
                    # Only nonnegative in-bounds INT32 indices reach this load.
                    attrs = {"input": self.inputs[leaf], "index_extent": min(source.shape[0], 2**31)}
                dtype = "vpred" if node.dtype.value == "bool" else ("vf32" if node.dtype.floating else "vi32")
                workspace_args = ()
                if source in self.materialized and base in self.workspace_rotations:
                    attrs = {"dynamic_workspace": True, "memory_storage": storage}
                    workspace_args = (self.workspace_base(body, base),)
                value = self.emit(body, "arm_gather", dtype, valid, index, fallback, stride,
                    *workspace_args, storage=node.dtype.value, **attrs)
        elif node.op == "transpose":
            inverse = [None] * len(indices)
            for logical, source in enumerate(node.attr("axes")): inverse[source] = indices[logical]
            source_axis = node.attr("axes")[axis] if axis >= 0 else -1
            value = self.vector_expression(node.args[0], tuple(inverse), source_axis, predicate, body, cache)
        elif node.op == "index":
            try:
                self.view(node)
            except NotImplementedError:
                mapped = index_map(node.args[0].shape, node.attr("index"))
                source_axis, step = -1, 1
                for position, (output_axis, _, increment) in enumerate(mapped):
                    if output_axis == axis and axis >= 0: source_axis, step = position, increment
                if step == 1:
                    coordinates = self.index_coordinates(node, indices, body)
                    value = self.vector_expression(node.args[0], coordinates, source_axis, predicate, body, cache)
                else:
                    value = self.scalar_lanes(node, indices, axis, predicate, body)
            else:
                value = self.load_view(node, indices, axis, predicate, body)
        elif node.op == "broadcast_to":
            source = node.args[0]
            shift = len(node.shape) - len(source.shape)
            source_axis = axis - shift if axis >= shift else -1
            value = self.vector_expression(source, indices[shift:], source_axis, predicate, body, cache)
        elif node.op == "reshape":
            source = node.args[0]
            origin = source
            while origin not in self.materialized:
                if origin.op == 'reshape':
                    origin = origin.args[0]
                elif origin.op == 'after' and self.completed_capture_effect(origin.args[0]):
                    origin = origin.args[1]
                else:
                    break
            if origin in self.materialized and origin not in getattr(self, 'filling_materialized', ()):
                # Private snapshots are flat contiguous allocations, even when
                # the logical reshape merges several source dimensions.
                self.materialized[node] = self.materialized[origin]
                try:
                    value = self.vector_expression(node, indices, axis, predicate, body, cache)
                finally:
                    del self.materialized[node]
                cache[key] = value
                return value
            if source.op == 'gather':
                operands = (source.args[0], *(arg if not arg.shape else
                    (arg if arg.shape == source.shape else arg.broadcast_to(source.shape)).reshape(node.shape)
                    for arg in source.args[1:]))
                viewed = replace(source, type=node.type, args=operands)
                value = self.vector_expression(viewed, indices, axis, predicate, body, cache)
                cache[key] = value
                return value
            if source.dtype.value == 'i32' and len(source.shape) == 1:
                from .sve_reference import _increments
                step = _increments(self).increment(source, 0)
                if step is not None:
                    linear = self.linear_offset(node.shape, indices, body)
                    first = self.expression(source, (linear,), body, {})
                    stride = 0 if axis < 0 else math.prod(node.shape[axis + 1:])
                    increment = (step * stride + 2**31) % 2**32 - 2**31
                    value = self.emit(body, 'arm_index_i32', 'vi32', self.cast(body, first, 'i32'),
                                      self.const(body, increment, 'i32'))
                    cache[key] = value
                    return value
            mapped = unit_reshape_axes(source.shape, node.shape)
            # Splitting the last dimension never crosses a source row within a vector.
            contiguous = (axis == len(node.shape) - 1 and axis >= 0 and source.shape
                          and node.shape[-1] > 0 and source.shape[-1] % node.shape[-1] == 0)
            if mapped is not None:
                # Unit dimensions do not alter coordinates or vector direction,
                # including a transposed axis or a broadcast scalar.
                source_indices = tuple(indices[mapped[i]] if i in mapped else self.const(body, 0)
                                       for i in range(len(source.shape)))
                source_axis = next((i for i, output in mapped.items() if output == axis), -1)
                value = self.vector_expression(source, source_indices, source_axis, predicate, body, cache)
            elif contiguous:
                # Splitting a single row preserves every leading coordinate.
                # Rebuilding those coordinates from a global offset would
                # introduce signed divisions inside the vector loop.
                if (len(node.shape) > len(source.shape) and
                        node.shape[:len(source.shape)-1] == source.shape[:-1]):
                    prefix = len(source.shape) - 1
                    column = self.linear_offset(node.shape[prefix:], indices[prefix:], body)
                    source_indices = indices[:prefix] + (column,)
                else:
                    linear = self.linear_offset(node.shape, indices, body)
                    source_indices = self.unravel(source.shape, linear, body)
                # A split row bounds all active lanes, even after a pointwise
                # producer passes the flattened column to a mask or an index.
                if source.shape[-1] > node.shape[-1]:
                    cache[('row-span', source_indices[-1].name, predicate.name)] = node.shape[-1]
                    if (len(indices) >= 2 and
                            source.shape[-1] == node.shape[-2] * node.shape[-1]):
                        cache[('row-grid', source_indices[-1].name, predicate.name,
                               node.shape[-2:])] = indices[-2:]
                value = self.vector_expression(source, source_indices, len(source.shape) - 1,
                                               predicate, body, cache)
            else:
                from .reshape_vectors import lower as reshape_vector
                value = reshape_vector(self, node, indices, axis, predicate, body, cache)
                if value is None:
                    value = self.scalar_lanes(node, indices, axis, predicate, body)
        elif node.op == 'cast' and node.dtype.value == 'bf16' and node.args[0].dtype.value == 'i32':
            # INT32 -> FP32 -> BF16 can double-round near large integer ties.
            value = self.scalar_lanes(node, indices, axis, predicate, body)
        elif (node.op == 'pow' and node.dtype.value == 'f32' and (exponent := binary_exponent(node)) is not None
              and node.args[1] not in self.materialized and node.args[1] not in self.region_values):
            # Integer-to-FP32 rounding is exact throughout the range in which
            # powers of two are finite and nonzero.
            power = self.vector_expression(exponent, indices, axis, predicate, body, cache)
            one = self.emit(body, 'arm_splat', 'vf32', self.const(body, 1.0, 'f32'))
            value = self.emit(body, 'arm_scale', 'vf32', predicate, one, power)
        else:
            args = []
            for arg in node.args:
                shift = len(node.shape) - len(arg.shape)
                source_axis = axis - shift if axis >= shift else -1
                args.append(self.vector_expression(arg, indices[shift:], source_axis, predicate, body, cache))
            dtype = "vpred" if node.dtype.value == "bool" else ("vf32" if node.dtype.floating else "vi32")
            if node.op in INTEGER_OPS:
                value = lower_integer(self, node, args, body, predicate)
            elif node.op == 'exp':
                from .sve_math import exp_f32
                if dict(node.attrs).get('approximation') is not None:
                    from .approximate_exp import lower
                    value = lower(self, predicate, args[0], body, node.attr('approximation'))
                else:
                    value = exp_f32(self, predicate, args[0], body)
            elif node.op == 'pow':
                exponent = node.args[1]
                fixed = exponent.attr('value') if exponent.op == 'constant' else None
                if fixed == 0:
                    value = self.emit(body, 'arm_splat', 'vf32', self.const(body, 1, 'f32'))
                elif fixed == 1:
                    value = args[0]
                elif fixed == 2:
                    value = self.emit(body, 'arm_mul', 'vf32', predicate, args[0], args[0])
                else:
                    from .sve_fractional_pow import exponent
                    fractional = exponent(fixed)
                    attrs = {} if fractional is None else {'constant_exponent': fractional}
                    value = self.emit(body, 'arm_pow', 'vf32', predicate, *args, **attrs)
            elif node.op == 'log':
                from .sve_math import log_f32
                value = log_f32(self, predicate, args[0], body)
            elif node.op == 'tanh':
                from .sve_math import tanh_f32
                value = tanh_f32(self, predicate, args[0], body)
            elif node.op == 'fma':
                value = self.emit(body, 'arm_fma', 'vf32', predicate, args[2], args[0], args[1])
            elif node.op in {'sin', 'cos'}:
                from .sve_trigonometry import trig_f32
                value = trig_f32(self, predicate, args[0], body, node.op)
            elif node.op == 'bitcast':
                if node.dtype.value in {'i8', 'u8'}:
                    value = self.emit(body, 'arm_cast', 'vi32', predicate, args[0],
                                      source=node.args[0].dtype.value, target=node.dtype.value)
                else:
                    operation = 'arm_reinterpret_i32' if node.dtype.value == 'i32' else 'arm_reinterpret_f32'
                    value = self.emit(body, operation, dtype, args[0])
            elif node.op == "cast":
                source = node.args[0].dtype.value
                if source == 'bool':
                    value = self.emit(body,'arm_predicate_to_integer','vi32',predicate,args[0])
                    if node.dtype.value != 'i32':
                        value = self.emit(body,'arm_cast',dtype,predicate,value,source='i32',target=node.dtype.value)
                elif node.dtype.value == 'bool':
                    if node.args[0].dtype.floating:
                        zero = self.emit(body,'arm_splat','vf32',self.const(body,0,'f32'))
                        value = self.emit(body,'arm_ne','vpred',predicate,args[0],zero)
                    else:
                        value = self.emit(body,'arm_to_predicate','vpred',predicate,args[0])
                else:
                    value = self.emit(body, "arm_cast", dtype, predicate, *args,
                                      source=source, target=node.dtype.value, **dict(node.attrs))
            elif node.args[-1].dtype.value in {"i8", "u8", "i32"}:
                value = self.emit(body, "arm_integer_" + node.op, dtype, predicate, *args)
                if node.dtype.value in {"i8", "u8"} and node.op in {"add", "sub", "mul"}:
                    value = self.emit(body, "arm_cast", "vi32", predicate, value,
                                      source="i32", target=node.dtype.value)
            else:
                value = self.emit(body, "arm_" + node.op, dtype, predicate, *args)
            if node.dtype.value == "f16" and node.op != "cast":
                value = self.emit(body, "arm_half_round", "vf32", predicate, value)
            elif node.dtype.value == "bf16" and node.op != "cast":
                value = self.emit(body, "arm_bfloat_round", "vf32", predicate, value)
        cache[key] = value
        return value

    def horizontal(self, node):
        from .sve_predicate_reduce import horizontal as predicate_horizontal
        predicates = predicate_horizontal(self, (node,))
        if predicates is not None:
            return predicates
        from .sve_row_interleave import lower as interleave_rows
        interleaved = interleave_rows(self, (node,))
        if interleaved is not None:
            return interleaved
        from .sve_extrema import horizontal
        extrema = horizontal(self, node)
        if extrema is not None:
            return extrema
        count = math.prod(node.shape)
        if not count: return []
        source, axis = node.args[0], node.attr("axis")
        length, width = source.shape[axis], self.schedule.tile[1]
        outer, iv = [], self.value("i64")
        remaining, indices = iv, []
        for dim in reversed(node.shape):
            indices.append(self.binary(outer, "rem", remaining, self.const(outer, dim)))
            remaining = self.binary(outer, "idiv", remaining, self.const(outer, dim))
        indices.reverse()
        if node.op == "sum" and dict(node.attrs).get("order") == "reassociated":
            result = self.reassociated_sum(node, tuple(indices), outer)
            offset = self.binary(outer, "add", iv, self.workspace_base(outer, self.reductions[node] * 4, unit=4))
            outer.append(Instruction("pack_store", args=(offset, result)))
            if axis == len(source.shape)-1 and not node.attr('keepdims') and width == 2 * self.lanes:
                from .sve_lane_reuse import stage_operand
                staged = stage_operand(self, outer, iv, indices, node.shape, length)
                if staged is not None:
                    return staged
            return [Instruction("for", attrs={"iv": iv, "extent": count}, body=outer)]
        inner, chunk, acc = [], self.value("i64"), self.value("f32")
        start = self.binary(inner, "mul", chunk, self.const(inner, width))
        update = acc
        for vector in range(width // self.lanes):
            col = self.binary(inner, "add", start, self.const(inner, vector * self.lanes))
            available = self.binary(inner, "sub", self.const(inner, length), col)
            predicate = self.emit(inner, "arm_predicate", "vpred", available)
            safe_col = self.minimum(inner, col, self.const(inner, max(0, length - 1)))
            source_indices = list(indices)
            if node.attr("keepdims"): source_indices[axis] = safe_col
            else: source_indices.insert(axis, safe_col)
            value = self.vector_expression(source, tuple(source_indices), axis, predicate, inner, {})
            if node.op == "sum":
                update = self.emit(inner, "arm_horizontal_sum", "f32", predicate, update, value)
            else:
                part = self.emit(inner, "arm_horizontal_" + node.op, "f32", predicate, value)
                update = self.emit(inner, "maximum" if node.op == "max" else "minimum", "f32", update, part)
        result = self.value("f32")
        outer.append(Instruction("reduce", result, (update,),
            {"iv": chunk, "acc": acc, "extent": (length + width - 1) // width,
             "initial": reduction_identity(node)}, inner))
        offset = self.binary(outer, "add", iv, self.workspace_base(outer, self.reductions[node] * 4, unit=4))
        outer.append(Instruction("pack_store", args=(offset, result)))
        return [Instruction("for", attrs={"iv": iv, "extent": count}, body=outer)]

    def integer_horizontal(self, node):
        from .sve_predicate_reduce import horizontal as predicate_horizontal
        predicates = predicate_horizontal(self, (node,))
        if predicates is not None:
            return predicates
        count = math.prod(node.shape)
        if not count: return []
        from .sve_integer_reduce import register_accumulation, horizontal_values
        if register_accumulation(self, (node,)):
            outer, output = [], self.value('i64')
            indices = list(self.unravel(node.shape, output, outer))
            reduced = list(indices)
            if node.attr('keepdims'): reduced.pop(node.attr('axis'))
            result, = horizontal_values(self, (node,), reduced, outer)
            self.materialized_store(node, tuple(indices), result, outer)
            return [Instruction('for', attrs={'iv': output, 'extent': count}, body=outer)]
        source,axis = node.args[0],node.attr('axis')
        length = source.shape[axis]
        outer,inner = [],[]
        output,chunk = self.value('i64'),self.value('i64')
        accumulator,result = self.value('i32'),self.value('i32')
        indices = list(self.unravel(node.shape,output,outer))
        start = self.binary(inner,'mul',chunk,self.const(inner,self.lanes))
        predicate = self.emit(inner,'arm_predicate','vpred',
                              self.binary(inner,'sub',self.const(inner,length),start))
        coordinates = list(indices)
        if node.attr('keepdims'): coordinates[axis] = start
        else: coordinates.insert(axis,start)
        value = self.vector_expression(source,tuple(coordinates),axis,predicate,inner,{})
        part = self.emit(inner,'arm_horizontal_'+node.op+'_i32','i32',predicate,value)
        operation = {'sum':'add','max':'maximum','min':'minimum'}[node.op]
        update = self.emit(inner,operation,'i32',accumulator,part)
        outer.append(Instruction('reduce',result,(update,),
            {'iv':chunk,'acc':accumulator,'extent':(length+self.lanes-1)//self.lanes,
             'initial':reduction_identity(node)},inner))
        self.materialized_store(node,tuple(indices),result,outer)
        return [Instruction('for',attrs={'iv':output,'extent':count},body=outer)]

    def reassociated_sum(self, node, indices, outer):
        from .reduction_math import lower as staged_math
        reduced = list(indices)
        if node.attr('keepdims'):
            reduced.pop(node.attr('axis'))
        staged = staged_math(self, (node,), tuple(reduced), outer)
        if staged is not None:
            return staged[0]
        begin = len(outer)
        source, axis = node.args[0], node.attr("axis")
        length, width = source.shape[axis], self.schedule.tile[1]
        vectors = max(1, min(width // self.lanes, (length + self.lanes - 1) // self.lanes))
        full_predicate = self.emit(outer, "arm_predicate", "vpred", self.const(outer, self.lanes))
        inner, chunk = [], self.value("i64")
        start = self.binary(inner, "mul", chunk, self.const(inner, width))
        accumulators, updates, results = [], [], []
        shared_reads = {}

        def contribution(col, predicate, body, block_offset=None):
            source_indices = list(indices)
            if node.attr("keepdims"): source_indices[axis] = col
            else: source_indices.insert(axis, col)
            if block_offset is None:
                return self.vector_expression(source, tuple(source_indices), axis, predicate, body, {})
            # Only share proven, full-chunk reads. Expression temporaries may
            # be consumed by contraction and must not escape their vector.
            cache = shared_reads.copy()
            cache['full_chunk', col, predicate] = (chunk, width, block_offset)
            previous = getattr(self, '_factor_stream_origin', False)
            self._factor_stream_origin = axis == len(source.shape) - 1 and length >= 4 * width
            try:
                value = self.vector_expression(source, tuple(source_indices), axis, predicate, body, cache)
            finally:
                self._factor_stream_origin = previous
            for key, read in cache.items():
                if isinstance(key, tuple) and key and key[0] in ('expanded-pair', 'chunk-broadcast'):
                    shared_reads[key] = read
            return value

        def accumulate(body, predicate, acc, value):
            # Only the terminal product of this reduction may be contracted.
            if (self.schedule.math_mode == 'fast' and body and body[-1].op == 'arm_mul'
                    and body[-1].result == value):
                product = body.pop()
                return self.emit(body, 'arm_fma', 'vf32', predicate, acc, *product.args[1:])
            return self.emit(body, 'arm_add', 'vf32', predicate, acc, value)

        coordinates = []
        anchor = self.group_anchor(source) if length >= 2 * width and vectors >= 2 else None
        for vector in range(vectors):
            acc, result = self.value("vf32"), self.value("vf32")
            col = self.binary(inner, "add", start, self.const(inner, vector * self.lanes))
            if anchor is None:
                value = contribution(col, full_predicate, inner, vector * self.lanes)
                updates.append(accumulate(inner, full_predicate, acc, value))
            source_indices = list(indices)
            if node.attr('keepdims'): source_indices[axis] = col
            else: source_indices.insert(axis, col)
            coordinates.append(tuple(source_indices))
            accumulators.append(acc)
            results.append(result)
        if anchor is not None:
            values = self.group_expressions(source, anchor, coordinates, axis, full_predicate, inner)
            for acc, value in zip(accumulators, values):
                updates.append(self.emit(inner, 'arm_add', 'vf32', full_predicate, acc, value))
        attrs = {"iv": chunk, "extent": length // width,
                 "accs": tuple(accumulators), "results": tuple(results)}
        # Expose independent conversion chains without reordering the sums.
        if shared_reads and vectors <= 2 and length >= 4 * width:
            attrs['unroll_count'] = 2
            _fold_exact_products(inner, updates)
        outer.append(Instruction("reduce_group", args=tuple(updates), attrs=attrs, body=inner))
        # Keep masks and tail preservation out of the full-vector main loop.
        for vector, partial in enumerate(results):
            count = length % width - vector * self.lanes
            if count <= 0: continue
            predicate = self.emit(outer, "arm_predicate", "vpred", self.const(outer, count))
            col = self.const(outer, length // width * width + vector * self.lanes)
            value = contribution(col, predicate, outer)
            added = accumulate(outer, predicate, partial, value)
            results[vector] = self.emit(outer, "arm_select", "vf32", predicate, predicate, added, partial)
        result = results[0]
        for partial in results[1:]: result = self.emit(outer, "arm_add", "vf32", full_predicate, result, partial)
        result = self.emit(outer, "arm_horizontal_tree_sum", "f32", full_predicate, result)
        from .reduction_prefetch import apply
        apply(self, node, outer, begin)
        return result

    @staticmethod
    def group_key(node, indices, axis):
        return ('group-exp', node, tuple(0 if dim == 1 else index.name
                                       for dim, index in zip(node.shape, indices)),
                -1 if axis >= 0 and node.shape[axis] == 1 else axis)

    def group_anchor(self, source, *, unmaterialized=()):
        # Only coordinate-preserving consumers may use a group substitution.
        # Layout changes and materialized reductions are boundaries, not aliases.
        pointwise = {'add', 'sub', 'mul', 'div', 'sqrt', 'abs', 'log', 'cast', 'floor', 'ceil', 'trunc', 'round_even',
                     'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'select', 'logical_and', 'logical_or', 'logical_xor', 'logical_not'}
        pointwise |= INTEGER_OPS
        anchors, valid, seen = [], True, set()

        def visit(node):
            nonlocal valid
            if node in seen or not valid: return
            seen.add(node)
            if (node in self.materialized and node not in unmaterialized or node.op in {'input', 'constant'}
                    or (node in self.row_cache_values and self.row_cache_values[node][1])): return
            if node.op == 'exp':
                if node.shape == source.shape: anchors.append(node)
                return
            if node.op not in pointwise:
                valid = False
                return
            for arg in node.args: visit(arg)

        visit(source)
        return anchors[0] if valid and anchors else None

    def group_expressions(self, source, anchor, coordinates, axis, predicate, body, *, cache=None):
        caches = [dict(cache or {}) for _ in coordinates]
        values = [self.vector_expression(anchor.args[0], indices, axis, predicate, body, cache)
                  for indices, cache in zip(coordinates, caches)]
        from .sve_math import exp_group_f32
        if dict(anchor.attrs).get('approximation') is not None:
            from .approximate_exp import group
            results = group(self, predicate, values, body, anchor.attr('approximation'))
        else:
            results = exp_group_f32(self, predicate, values, body)
        return [self.vector_expression(source, indices, axis, predicate, body,
                                       {**cache, self.group_key(anchor, indices, axis): result})
                for indices, cache, result in zip(coordinates, caches, results)]

    def vertical(self, node):
        from .predicate_bounds import lower as bounded
        result = bounded(self, node)
        if result is not None:
            return result
        from .sve_column_interleave import lower
        interleaved = lower(self, (node,))
        if interleaved is not None:
            return interleaved
        source = node.args[0]
        m, n = source.shape
        if not n: return []
        width = self.schedule.tile[1]
        outer, group = [], self.value("i64")
        start = self.binary(outer, "mul", group, self.const(outer, width))
        for vector in range(width // self.lanes):
            col = self.binary(outer, "add", start, self.const(outer, vector * self.lanes))
            valid = self.binary(outer, "lt", col, self.const(outer, n), "bool")
            nested, inner = [], []
            predicate = self.emit(nested, "arm_predicate", "vpred",
                                  self.binary(nested, "sub", self.const(nested, n), col))
            initial = self.emit(nested, "arm_splat", "vf32", self.const(nested, reduction_identity(node), "f32"))
            row, acc, result = self.value("i64"), self.value("vf32"), self.value("vf32")
            value = self.vector_expression(source, (row, col), 1, predicate, inner, {})
            op = {"sum": "add", "max": "maximum", "min": "minimum"}[node.op]
            update = self.emit(inner, "arm_" + op, "vf32", predicate, acc, value)
            nested.append(Instruction("reduce", result, (update,),
                {"iv": row, "acc": acc, "extent": m, "initial": initial}, inner))
            offset = self.binary(nested, "add", col, self.workspace_base(nested, self.reductions[node] * 4, unit=4))
            nested.append(Instruction("arm_workspace_store", args=(predicate, offset, result)))
            outer.append(Instruction("if", args=(valid,), body=nested))
        return [Instruction("for", attrs={"iv": group, "extent": (n + width - 1) // width}, body=outer)]

    def output_strategy(self, node):
        n = node.shape[-1] if node.shape else 1
        bn = self.schedule.tile[1]
        return self.group_anchor(node) if node.dtype.value == 'f32' and n >= 2 * bn and bn >= 2 * self.lanes else None

    def output(self, node, output_id, *, outputs=None):
        from .vector_domain import axis, coordinates, evaluate
        if outputs is None and node not in self.materialized:
            from .sve_interleaved_output import lower
            interleaved = lower(self, node, output_id)
            if interleaved is not None:
                return interleaved
        outputs = ((output_id, node),) if outputs is None else outputs
        vector_axis = axis(node.shape)
        m, n = (math.prod(node.shape[:vector_axis]), node.shape[vector_axis]) if node.shape else (1, 1)
        if not m or not n: return []
        bm, bn, _ = self.schedule.tile
        anchor = self.output_strategy(node)
        if vector_axis == len(node.shape) - 1 and (anchor is not None or (len(outputs) > 1 and n >= 4 * self.lanes)):
            return self.grouped_output(node, output_id, anchor, outputs=outputs)
        rows, columns = [], []
        row_group, col_group = self.value("i64"), self.value("i64")
        row_start = self.binary(rows, "mul", row_group, self.const(rows, bm))
        col_start = self.binary(columns, "mul", col_group, self.const(columns, bn))
        for lane in range(bm):
            row = self.binary(columns, "add", row_start, self.const(columns, lane))
            row_valid = self.binary(columns, "lt", row, self.const(columns, m), "bool")
            for vector in range(bn // self.lanes):
                col = self.binary(columns, "add", col_start, self.const(columns, vector * self.lanes))
                valid = self.binary(columns, "and", row_valid,
                                    self.binary(columns, "lt", col, self.const(columns, n), "bool"), "bool")
                nested = []
                predicate = self.emit(nested, "arm_predicate", "vpred",
                                      self.binary(nested, "sub", self.const(nested, n), col))
                indices = coordinates(self, node.shape, vector_axis, row, col, nested)
                cache = {}
                for output_id, output in outputs:
                    value, = evaluate(self, (output,), indices, vector_axis, predicate, nested, cache)
                    offset = self.output_offset(output.shape, indices, nested)
                    store = _OUTPUT_STORES[output.dtype.value]
                    attrs = {"output": output_id}
                    if vector_axis != len(output.shape) - 1:
                        attrs['vector_axis'] = vector_axis
                    nested.append(Instruction(store, args=(predicate, offset, value), attrs=attrs))
                columns.append(Instruction("if", args=(valid,), body=nested))
        rows.append(Instruction("for", attrs={"iv": col_group, "extent": (n + bn - 1) // bn}, body=columns))
        return [Instruction("for", attrs={"iv": row_group, "extent": (m + bm - 1) // bm}, body=rows)]

    def grouped_output(self, node, output_id, anchor, *, outputs=None, row_index=None):
        from .approximate_exp import group_for_node
        outputs = ((output_id, node),) if outputs is None else outputs

        m, n = math.prod(node.shape[:-1]), node.shape[-1]
        bm, bn, _ = self.schedule.tile
        if len(outputs) > 1:
            bn = max(bn, 4 * self.lanes)
        rows, columns = [], []
        row_group, col_group = self.value('i64'), self.value('i64')
        row_start = (self.binary(rows, 'mul', row_group, self.const(rows, bm))
                     if row_index is None else row_index)
        col_start = self.binary(columns, 'mul', col_group, self.const(columns, bn))
        predicate = self.emit(rows, 'arm_full_predicate', 'vpred')

        def store(body, indices, pg, value, output_id):
            offset = self.output_offset(self.kernel.outputs[output_id].shape, indices, body)
            operation = _OUTPUT_STORES[self.kernel.outputs[output_id].dtype.value]
            body.append(Instruction(operation, args=(pg, offset, value), attrs={'output': output_id}))

        for lane in range(bm if row_index is None else 1):
            row = (self.binary(columns, 'add', row_start, self.const(columns, lane))
                   if row_index is None else row_index)
            valid = self.binary(columns, 'lt', row, self.const(columns, m), 'bool')
            nested = []
            cols = [self.binary(nested, 'add', col_start, self.const(nested, v * self.lanes))
                    for v in range(bn // self.lanes)]
            coordinates = [self.unravel(node.shape[:-1], row, nested) + (col,) for col in cols]
            caches = [{} for _ in cols]
            values = ([self.vector_expression(anchor.args[0], indices, len(node.shape) - 1,
                                             predicate, nested, cache)
                       for indices, cache in zip(coordinates, caches)] if anchor is not None else [])

            # Store inside each branch so group results need no cross-branch phi
            # and no new materialized exp tensor or workspace allocation.
            def consume(body, results, *, vector_major=False):
                local = ([{**cache, self.group_key(anchor, indices, len(node.shape) - 1): result}
                          for indices, cache, result in zip(coordinates, caches, results)]
                         if anchor is not None else caches)
                # Prefer contiguous stores unless retained values create pressure.
                positions = list(zip(cols, coordinates, local))
                order = (((output_id, output, col, indices, cache)
                          for col, indices, cache in positions for output_id, output in outputs)
                         if vector_major else
                         ((output_id, output, col, indices, cache)
                          for output_id, output in outputs for col, indices, cache in positions))
                for output_id, output, col, indices, cache in order:
                        value = self.vector_expression(output, indices, len(output.shape) - 1, predicate, body, cache)
                        store(body, indices, predicate, value, output_id)

            if anchor is not None:
                group_for_node(anchor, self, predicate, values, nested, consume)
            else:
                header = list(nested)
                consume(nested, ())
                if len(outputs) > 1:
                    from .register_pressure import acyclic_simd_liveness
                    pressure = acyclic_simd_liveness(nested)
                    if pressure is not None and pressure['simd_values'] > 32:
                        original = nested
                        nested, caches = list(header), [{} for _ in cols]
                        consume(nested, (), vector_major=True)
                        alternative = acyclic_simd_liveness(nested)
                        if alternative is None or alternative['simd_values'] >= pressure['simd_values']:
                            nested = original
            columns.append(Instruction('if', args=(valid,), body=nested))
        rows.append(Instruction('for', attrs={'iv': col_group, 'extent': n // bn}, body=columns))
        if n % bn:
            for lane in range(bm if row_index is None else 1):
                row = (self.binary(rows, 'add', row_start, self.const(rows, lane))
                       if row_index is None else row_index)
                valid = self.binary(rows, 'lt', row, self.const(rows, m), 'bool')
                tail = []
                fragments = []
                for output_index, (output_id, output) in enumerate(outputs):
                    for fragment, start in enumerate(range(n // bn * bn, n, self.lanes)):
                        if output_index == 0:
                            col = self.const(tail, start)
                            pg = self.emit(tail, 'arm_predicate', 'vpred', self.const(tail, min(self.lanes, n - start)))
                            indices = self.unravel(node.shape[:-1], row, tail) + (col,)
                            fragments.append((col, pg, indices, {}))
                        col, pg, indices, cache = fragments[fragment]
                        value = self.vector_expression(output, indices, len(output.shape) - 1, pg, tail, cache)
                        store(tail, indices, pg, value, output_id)
                rows.append(Instruction('if', args=(valid,), body=tail))
        return rows if row_index is not None else [Instruction('for', attrs={'iv': row_group, 'extent': (m + bm - 1) // bm}, body=rows)]

    def cached_outputs(self, outputs, anchors, base, width=1024):
        """Reuse bounded private tiles while keeping each output stream contiguous."""
        # Legal SVE lengths include non-powers of two; both producer forms must
        # cover the whole tile without accessing the next private cache slot.
        width = width // (4 * self.lanes) * (4 * self.lanes)
        shape = outputs[0][1].shape
        m, n = math.prod(shape[:-1]), shape[-1]
        # Whole vectors may cross row boundaries as a group, never within one
        # vector. Recover each vector's coordinates for broadcasting and views.
        flatten = n < 1024 and n % self.lanes == 0
        if flatten:
            m, n = 1, m * n
        row, tile = self.value('i64'), self.value('i64')
        rows, tiles = [], []
        start = self.binary(tiles, 'mul', tile, self.const(tiles, width))

        def vector_loop(consume):
            vector = self.value('i64')
            body, active = [], []
            local = self.binary(body, 'mul', vector, self.const(body, self.lanes))
            col = self.binary(body, 'add', start, local)
            valid = self.binary(body, 'lt', col, self.const(body, n), 'bool')
            pg = self.emit(active, 'arm_predicate', 'vpred',
                           self.binary(active, 'sub', self.const(active, n), col))
            indices = (self.unravel(shape, col, active) if flatten else
                       self.unravel(shape[:-1], row, active) + (col,))
            consume(active, pg, indices, local, col)
            body.append(Instruction('if', args=(valid,), body=active))
            return Instruction('for', attrs={'iv': vector, 'extent': width // self.lanes}, body=body)

        def position(body, slot, local):
            offset = self.workspace_base(body, base * 4, unit=4, addend=slot * width)
            return self.binary(body, 'add', offset, local)

        def produce(body, pg, indices, local, col):
            cache = {}
            for slot, anchor in enumerate(anchors):
                value = self.vector_expression(anchor, indices, len(shape) - 1, pg, body, cache)
                body.append(Instruction('arm_workspace_store', args=(pg, position(body, slot, local), value)))
        if len(anchors) == 1 and anchors[0].op == 'exp' and self.schedule.tile[1] >= 2 * self.lanes:
            from .approximate_exp import group_for_node
            full, grouped = [], []
            pg = self.emit(full, 'arm_full_predicate', 'vpred')
            group = self.value('i64')
            first = self.binary(grouped, 'mul', group, self.const(grouped, 4 * self.lanes))
            offsets, values = [], []
            for lane in range(4):
                local = self.binary(grouped, 'add', first, self.const(grouped, lane * self.lanes))
                col = self.binary(grouped, 'add', start, local)
                indices = (self.unravel(shape, col, grouped) if flatten else
                           self.unravel(shape[:-1], row, grouped) + (col,))
                values.append(self.vector_expression(anchors[0].args[0], indices, len(shape) - 1,
                                                     pg, grouped, {}))
                offsets.append(local)
            def save(body, results):
                for local, value in zip(offsets, results):
                    body.append(Instruction('arm_workspace_store', args=(pg, position(body, 0, local), value)))
            group_for_node(anchors[0], self, pg, values, grouped, save)
            full.append(Instruction('for', attrs={'iv': group, 'extent': width // (4 * self.lanes)}, body=grouped))
            valid = self.binary(tiles, 'le', self.binary(tiles, 'add', start, self.const(tiles, width)),
                                self.const(tiles, n), 'bool')
            tiles.append(Instruction('if', args=(valid,), body=full))
            partial = self.binary(tiles, 'eq', valid, self.const(tiles, False, 'bool'), 'bool')
            tiles.append(Instruction('if', args=(partial,), body=[vector_loop(produce)]))
        else:
            tiles.append(vector_loop(produce))
        for output_id, output in outputs:
            needed, seen = set(), set()
            def visit(node):
                if node in seen:
                    return
                seen.add(node)
                if node in anchors:
                    needed.add(node)
                elif node not in self.materialized:
                    for arg in node.args:
                        visit(arg)
            visit(output)
            def consume(body, pg, indices, local, col):
                cache = {}
                for slot, anchor in enumerate(anchors):
                    if anchor in needed:
                        value = self.emit(body, 'arm_workspace_load', 'vf32', pg,
                                          position(body, slot, local), splat=False)
                        cache[self.group_key(anchor, indices, len(shape) - 1)] = value
                value = self.vector_expression(output, indices, len(shape) - 1, pg, body, cache)
                offset = self.binary(body, 'add', self.binary(body, 'mul', row, self.const(body, n)), col)
                body.append(Instruction(_OUTPUT_STORES[output.dtype.value], args=(pg, offset, value),
                                        attrs={'output': output_id}))
            tiles.append(vector_loop(consume))
        rows.append(Instruction('for', attrs={'iv': tile, 'extent': (n + width - 1) // width}, body=tiles))
        return [Instruction('for', attrs={'iv': row, 'extent': m}, body=rows)]

    def vector_scan(self, node):
        axis = node.attr("axis")
        if axis == len(node.shape) - 1:
            if node.dtype.value == 'i32' and node.shape[axis] >= self.lanes:
                from .sve_scan import integer_horizontal_scan
                return integer_horizontal_scan(self, node)
            return self.scalar_scan(node)
        if not math.prod(node.shape): return []
        length, width = node.shape[axis], node.shape[-1]
        independent = node.shape[:axis] + node.shape[axis + 1:-1]
        outer, chunks, step = [], [], []
        line, chunk, position = self.value("i64"), self.value("i64"), self.value("i64")
        start = self.binary(chunks, "mul", chunk, self.const(chunks, self.lanes))
        predicate = self.emit(chunks, "arm_predicate", "vpred",
                              self.binary(chunks, "sub", self.const(chunks, width), start))
        coordinates = list(self.unravel(independent, line, chunks))
        index = (self.binary(step, "sub", self.const(step, length - 1), position)
                 if node.attr("reverse") else position)
        coordinates.insert(axis, index)
        coordinates.append(start)
        floating = node.dtype.floating
        vector_type, scalar_type = ("vf32", "f32") if floating else ("vi32", "i32")
        initial = self.emit(chunks, "arm_splat" if floating else "arm_splat_i32", vector_type,
                            self.const(chunks, 0, scalar_type))
        accumulator, result = self.value(vector_type), self.value(vector_type)
        term = self.vector_expression(node.args[0], tuple(coordinates), len(node.shape) - 1, predicate, step, {})
        update = self.emit(step, "arm_add" if floating else "arm_integer_add", vector_type, predicate, accumulator, term)
        offset = self.linear_offset(node.shape, coordinates, step, self.materialized[node][0] // 4)
        value = accumulator if node.attr("exclusive") else update
        step.append(Instruction("arm_workspace_store" if floating else "arm_workspace_store_i32",
                                args=(predicate, offset, value)))
        chunks.append(Instruction("reduce", result, (update,),
            {"iv": position, "acc": accumulator, "extent": length, "initial": initial}, step))
        outer.append(Instruction("for", attrs={"iv": chunk, "extent": (width + self.lanes - 1) // self.lanes}, body=chunks))
        return [self.workspace_begin(node), Instruction("for", attrs={"iv": line, "extent": math.prod(independent)}, body=outer)]

    def copy_to_materialized(self, source, destination):
        from .broadcast_retention import lower_copy
        return lower_copy(self, source, destination, self._copy_to_materialized)

    def _copy_to_materialized(self, source, destination):
        if (source in self.materialized and self.materialized[source] == self.materialized[destination]
                and source.type == destination.type):
            return []
        if not self.region_vectorize or math.prod(destination.shape) == 1:
            return Lowerer.copy_to_materialized(self, source, destination)
        if not math.prod(destination.shape): return []
        from .select_math import cloned_value
        cloned_value(self, source, destination)
        from .active_rows import lower as active_rows
        bounded = active_rows(self, source, destination)
        if bounded is not None:
            return bounded
        from .vector_domain import axis, coordinates, evaluate
        shape = destination.shape
        # Reshaping preserves linear order. Copy along the source's rows so
        # vectors do not cross a strided input's physical row boundaries.
        while source.op == 'reshape' and source not in self.materialized:
            source = source.args[0]
            shape = source.shape
        vector_axis = axis(shape)
        m, n = (math.prod(shape[:vector_axis]), shape[vector_axis]) if shape else (1, 1)
        rows, columns = [], []
        row, chunk = self.value('i64'), self.value('i64')
        col = self.binary(columns, 'mul', chunk, self.const(columns, self.lanes))
        predicate = self.emit(columns, 'arm_predicate', 'vpred',
                              self.binary(columns, 'sub', self.const(columns, n), col))
        indices = coordinates(self, shape, vector_axis, row, col, columns)
        value, = evaluate(self, (source,), indices, vector_axis, predicate, columns, {})
        if destination.dtype.value == 'bool':
            value = self.emit(columns, 'arm_predicate_to_integer', 'vi32', predicate, value)
        base, storage = self.materialized[destination]
        offset = self.linear_offset(shape, indices, columns, base // 4)
        columns.append(Instruction('arm_workspace_store' if storage == 'f32' else 'arm_workspace_store_i32',
                                   args=(predicate, offset, value)))
        rows.append(Instruction('for', attrs={'iv': chunk, 'extent': (n + self.lanes - 1) // self.lanes}, body=columns))
        return [self.workspace_begin(destination), Instruction('for', attrs={'iv': row, 'extent': m}, body=rows)]

    def loop_updates(self, region, moving, following, inplace, groups):
        if self.region_vectorize:
            from .loop_state import deferred_state_groups
            groups = (*groups, *deferred_state_groups(region, moving, following, inplace, self.materialized))
        return super().loop_updates(region, moving, following, inplace, groups)

    def update_materialized_group(self, sources, destinations, *, inplace=True):
        if not self.region_vectorize:
            return Lowerer.update_materialized_group(self, sources, destinations, inplace=inplace)
        from .vector_domain import axis, coordinates, evaluate
        shape = destinations[0].shape
        vector_axis = axis(shape)
        width = shape[vector_axis]
        rows, columns, cache = [], [], {}
        row, chunk = self.value('i64'), self.value('i64')
        col = self.binary(columns, 'mul', chunk, self.const(columns, self.lanes))
        predicate = self.emit(columns, 'arm_predicate', 'vpred',
                              self.binary(columns, 'sub', self.const(columns, width), col))
        indices = coordinates(self, shape, vector_axis, row, col, columns)
        values = evaluate(self, sources, indices, vector_axis, predicate, columns, cache)
        for destination, value in zip(destinations, values):
            base, storage = self.materialized[destination]
            offset = self.linear_offset(shape, indices, columns, base // 4)
            columns.append(Instruction('arm_workspace_store' if storage == 'f32' else 'arm_workspace_store_i32',
                                       args=(predicate, offset, value)))
        rows.append(Instruction('for', attrs={'iv': chunk, 'extent': (width + self.lanes - 1) // self.lanes}, body=columns))
        bases = tuple(self.materialized[destination][0] for destination in destinations)
        markers = ([Instruction('workspace_touch', attrs={'buffers': bases})] if inplace else
                   [self.workspace_begin(destination) for destination in destinations])
        return markers + [Instruction('for', attrs={'iv': row, 'extent': math.prod(shape[:vector_axis])}, body=rows)]

    def loop_invariants(self, nodes, leaders, moving, *, max_trips=None):
        plan = getattr(self, 'block_plan', None)
        if plan is not None and plan.policy.reuse == 'none':
            return frozenset()
        from .loop_invariants import invariant_materializations, pointwise_candidates
        candidates = frozenset(n for n in nodes if n.op in {'sum', 'max', 'min', 'argmax', 'argmin', 'cumsum'})
        candidates |= pointwise_candidates(nodes, leaders, moving, self.materialized, max_trips=max_trips)
        return invariant_materializations(nodes, leaders, moving, candidates)

    @scoped_predicate_bounds
    @track_destinations
    @scoped_read_snapshots
    def materialize_nodes(self, nodes, *, once=(), first=None, available=(), force=(), outputs=(),
                          destinations=(), inplace_destinations=()):
        nodes = self.order_block_nodes(nodes, outputs)
        if self.region_vectorize:
            from .select_math import register_region
            register_region(self, nodes, outputs)
        self.note_loop_results(nodes)
        from .sve_reduction_group import reduction_groups
        from .indexed_reuse import reused_indexed_values
        retained = reused_indexed_values(nodes)
        if self.region_vectorize:
            from .repeated_vectors import candidates as repeated_vectors
            retained |= repeated_vectors(nodes, self.materialized, self.lanes)
        nodes = tuple(n for n in nodes if n not in available)
        if self.region_vectorize:
            # Evaluate merged-row expressions in their original vectorizable
            # coordinates before consumers flatten them for indexed access.
            from .indexed_reuse import indexed_update_values
            retained |= indexed_update_values(nodes, self.lanes)
        from .region_reuse import shared_expressions, shared_placements
        snapshots = set(self.materialized) | retained
        groups = reduction_groups(nodes, snapshots, once) if self.region_vectorize else tuple((n,) for n in nodes)
        shared = shared_expressions(nodes, self.materialized, exclude=once, groups=groups,
                                    min_elements=self.lanes, evaluated=self.region_values,
                                    guarded_values=getattr(self, '_select_math_plans', ()),
                                    retained=retained) if self.region_vectorize else ()
        from .consumer_materialization import consumer_groups, lower_consumer
        preferred = shared
        if getattr(self, 'early_fp32_columns', False):
            from .column_schedule import preferred as column_producers
            columns = column_producers(groups, snapshots, once, self.packing_consumers,
                set(outputs) | self.packing_outputs | retained | set(force), self.completed_capture_effect)
            if columns:
                from .lowering_decisions import record
                record(self, 'early_fp32_columns', columns[0])
                preferred = set(shared).union(columns)
        groups = consumer_groups(groups, preferred, snapshots, once=once)
        if self.region_vectorize:
            from .layout_work import expression_cost
            cost = expression_cost(nodes, groups, shared, self.materialized, self.region_values, retained)
            if cost is not None:
                self.expression_costs.append(cost)
        if self.buffer_refs and self.region_vectorize:
            from .sve_record_stream import lower as lower_records
            streamed = lower_records(self, nodes, outputs, once or shared or retained or force)
            if streamed is not None:
                return streamed
        placements = shared_placements(nodes, groups, shared, self.materialized, self.region_values, retained)
        result, bounded = [], set()
        for group_index, group in enumerate(groups):
            node = group[0]
            if node in bounded:
                continue
            from .region_epilogue import lower_epilogue
            epilogue = lower_epilogue(self, groups, group_index, outputs, once=once,
                retained=retained | frozenset(force), destinations=destinations,
                inplace_destinations=inplace_destinations)
            if epilogue is not None:
                instructions, consumed = epilogue
                result += instructions
                bounded.update(consumed)
                continue
            from .bounded_regions import lower_island
            island = lower_island(self, groups, group_index, outputs, shared, once=once,
                                  retained=retained | frozenset(force), destinations=destinations)
            if island is not None:
                instructions, consumed = island
                result += instructions
                bounded.update(consumed)
                continue
            cached_here = tuple(n for n in placements.get(node, ()) if n not in bounded)
            from .mapped_matrix_epilogue import frontier
            with frontier(self, groups, group_index, outputs,
                          excluded=set(once) | retained | set(force), destinations=inplace_destinations):
                fused = lower_consumer(self, group, cached_here, once=once)
            if fused is not None:
                result += fused
                continue
            for cached in cached_here:
                self.reserve_materialized(cached)
                result += self.copy_to_materialized(replace(cached), cached)
            body = result
            if node in once:
                body = []
                result.append(Instruction('if', args=(first,), body=body))
                if node.op in {'exp', 'log', 'tanh', 'sin', 'cos', 'pow'}:
                    self.reserve_materialized(node)
                    body += self.copy_to_materialized(replace(node), node)
                    continue
            if len(group) > 1:
                body += self.materialize_reductions(group)
                continue
            if node.op.startswith('memory_') and node.op not in {'memory_token', 'memory_anchor'}:
                from .predicate_bounds import invalidate
                invalidate(self)
                body += self.lower_memory(node)
                continue
            if node.op == 'assertion':
                body += self.lower_assertion(node)
                continue
            if node.op in {'matmul', 'batched_matmul'}:
                from .sve_matmul import materialize_matmul
                self.reserve_materialized(node)
                matrix = self.materialize_matrix(node)
                if matrix is not None:
                    body += matrix
                elif self.region_vectorize:
                    body += materialize_matmul(self, node)
                else:
                    body += Lowerer.copy_to_materialized(self, replace(node), node)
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
            if node in retained:
                self.reserve_materialized(node)
                body += self.copy_to_materialized(replace(node), node)
                continue
            if node.op not in {'sum', 'max', 'min', 'scatter', 'cumsum', 'argmax', 'argmin'}: continue
            self.reserve_materialized(node)
            if node.op in {'sum', 'max', 'min', 'argmax', 'argmin'}: self.reductions[node] = self.materialized[node][0] // 4
            if node.op == "scatter":
                body += self.vector_scatter(node) if self.region_vectorize else self.scalar_scatter(node)
            elif node.op == "cumsum":
                body += self.vector_scan(node) if self.region_vectorize else self.scalar_scan(node)
            elif node in self.reductions:
                if not self.region_vectorize:
                    # A distinct expression avoids reading the just-reserved result slot.
                    body += Lowerer.copy_to_materialized(self, replace(node), node)
                    continue
                vertical = len(node.args[0].shape) == 2 and node.attr("axis") == 0
                body.append(self.workspace_begin(node))
                if node.op in {'argmax', 'argmin'}:
                    body += self.indexed_vertical(node) if vertical else self.indexed_horizontal(node)
                else:
                    from .sve_axis_reduction import independent_reduction, lower_independent_reduction
                    if independent_reduction(node):
                        body += lower_independent_reduction(self, node)
                    elif not node.dtype.floating:
                        body += self.integer_horizontal(node)
                    else:
                        body += self.vertical(node) if vertical else self.horizontal(node)
        return result

    def materialize_matrix(self, node):
        return None

    @record_predicate_bounds
    def materialize_reductions(self, group):
        from .sve_reduction_group import lower_reduction_group
        body = []
        for node in group:
            self.reserve_materialized(node)
            self.reductions[node] = self.materialized[node][0] // 4
            body.append(self.workspace_begin(node))
        if len(group) > 1:
            return body + lower_reduction_group(self, group)
        node = group[0]
        from .sve_axis_reduction import independent_reduction, lower_independent_reduction
        if independent_reduction(node):
            return body + lower_independent_reduction(self, node)
        vertical = len(node.args[0].shape) == 2 and node.attr('axis') == 0
        return body + (self.vertical(node) if vertical else self.horizontal(node))

    def lower(self):
        from .layout_traversal import optimize_lowering
        return optimize_lowering(self, self.lower_default)

    def lower_default(self):
        from .sve_axis_reduction import scalar_stream_sum
        stream_sum = scalar_stream_sum(self)
        if stream_sum is not None:
            return stream_sum
        from .sve_byte_sum import lower as lower_byte_sum
        packed = lower_byte_sum(self)
        if packed is not None:
            return packed
        from .sve_integer_reduce import streaming_sum
        streaming = streaming_sum(self)
        if streaming is not None:
            return streaming
        from .sve_predicate_reduce import count_output
        counted = count_output(self)
        if counted is not None:
            return counted
        from .sve_prefix_reduction import lower as lower_prefix_reduction
        prefix = lower_prefix_reduction(self)
        if prefix is not None:
            return prefix
        from .sve_window import lower_spatial_columns
        columns = lower_spatial_columns(self)
        if columns is not None:
            return columns
        from .reshape_vectors import materialize_permutation
        permuted = materialize_permutation(self)
        if permuted is not None:
            return permuted
        from .window_input import materialize_reshape
        window_copy = materialize_reshape(self)
        if window_copy is not None:
            return window_copy
        if not any(math.prod(node.shape) for node in self.kernel.outputs) and not any(
                n.op == 'assertion' or n.op.startswith('memory_') for n in self.kernel.semantic_nodes):
            return self.make_program([], workspace_bytes=0)
        from .sve_register_rows import lower_register_rows
        registers = lower_register_rows(self)
        if registers is not None:
            return registers
        from .sve_row_cache import lower_cached_rows
        cached = lower_cached_rows(self)
        if cached is not None:
            return cached
        from .sve_axis_reduction import layout_guarded_reductions
        guarded = layout_guarded_reductions(self)
        if guarded is not None:
            return guarded
        from .sve_axis_reduction import lower_direct_reduction
        direct = lower_direct_reduction(self)
        if direct is not None:
            return direct
        body = self.materialize_nodes(self.kernel.nodes, outputs=self.kernel.outputs)
        if len(self.kernel.outputs) == 1:
            result = self.kernel.outputs[0]
            generated = self.output(result, 0)
            if not body and result.dtype.value == 'f16':
                from .sve_half_stream import lower as half_stream
                generated = half_stream(self, result, generated)
            body += generated
            return self.make_program(body, self.packing())
        from .output_fusion import output_cache_nodes, root_output_groups as output_groups
        strategies = tuple(self.output_strategy(node) for node in self.kernel.outputs)
        groups = output_groups(self.kernel.outputs, self.materialized, strategies)
        caches = [output_cache_nodes(group, self.materialized)
                  if len(group) > 1 and group[0][1].shape and math.prod(group[0][1].shape) >= 1024
                  and (group[0][1].shape[-1] >= 1024 or group[0][1].shape[-1] % self.lanes == 0)
                  else () for group in groups]
        slots = max(map(len, caches), default=0)
        base = self.reserve_workspace(slots * 4096, pinned=True) // 4 if slots else 0
        for group, anchors in zip(groups, caches):
            output_id, node = group[0]
            if anchors:
                body += self.cached_outputs(group, anchors, base)
            elif len(group) > 1 and node.shape and node.shape[-1] >= 1024:
                for output_id, output in group:
                    body += self.output(output, output_id)
            else:
                body += self.output(node, output_id, outputs=group)
        return self.make_program(body, self.packing())
