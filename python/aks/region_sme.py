"""SME matrix islands in an ordinary SVE control-flow driver."""

from dataclasses import fields, replace
import math

from .arm import SMELowerer
from .ir import Kernel, input_tensor
from .lowering import Instruction
from .schedule import Schedule
from .sme_integer import SMEInt8Lowerer, SMEFloat16Lowerer, SMEBFloat16Lowerer
from .sve_reduction import SVEReductionLowerer


REGIONS = {'loop_result', 'while_result', 'conditional_result'}


def has_region_products(kernel):
    from .source_memory import MEMORY_OPS
    return (any(n.op in REGIONS or n.op in MEMORY_OPS for n in kernel.nodes)
            and any(n.op in {'matmul', 'batched_matmul'} for n in kernel.semantic_nodes))


def matrix_features(program):
    operations = {'arm_bf16_pair_pipeline': 'sme-b16f32', 'arm_mopa': 'sme-f32f32', 'arm_mopa_i8': 'sme-i8i32',
                  'arm_mopa_f16': 'sme-f16f32', 'arm_mopa_bf16': 'sme-b16f32',
                  'arm_f64_mopa': 'sme-f64f64', 'arm_native_bfloat_pair': 'sve-bf16'}

    def walk(block):
        for ins in block:
            if ins.op == 'arm_stream' and (ins.attrs.get('mapped_consumer') or ins.attrs.get('retained_loop')):
                yield 'sme-fa64'
            if ins.op in operations:
                yield operations[ins.op]
            if ins.op in ('arm_f64_load', 'arm_gather') and ins.attrs.get('fa64_direct'):
                yield 'sme-fa64'
            if ins.op == 'arm_f64_fma' and ins.attrs.get('streaming'):
                yield 'sme-fa64'
            yield from walk(ins.body)

    return tuple(dict.fromkeys(walk([*program.setup, *program.body])))


class WorkspaceOutput:
    def packing(self, *args):
        return []

    def make_program(self, body, setup=None, workspace_bytes=None, **kwargs):
        if setup:
            raise ValueError('workspace matrix unexpectedly requires input preparation')

        def redirect(block):
            result = []
            for ins in block:
                if ins.op in {'arm_store', 'arm_store_i32'}:
                    pg, offset, value = ins.args
                    offset = self.binary(result, 'add', self.emit(result, 'idiv', 'i64',
                                         self.output_base, self.const(result, 4)), offset)
                    op = 'arm_workspace_store_i32' if ins.op == 'arm_store_i32' else 'arm_workspace_store'
                    result.append(Instruction(op, args=(pg, offset, value)))
                else:
                    result.append(replace(ins, body=redirect(ins.body)))
            return result

        return redirect(body)


class WorkspaceMatrixLowerer(WorkspaceOutput, SMELowerer):
    """Reuse ZA tiling with closed, contiguous workspace operands."""

    def load_view(self, node, indices, axis, predicate, body, *, direct_access=None):
        from .grid_shared_float import load_panel
        shared_panel = load_panel(self, node, indices, axis, predicate, body)
        if shared_panel is not None:
            return shared_panel
        from .fp32_panel_reads import load
        panel = load(self, node, indices, axis, predicate, body)
        if panel is not None:
            return panel
        base = self.operand_bases[self.dot.args.index(node)]
        outer, inner = (indices[1], indices[0]) if axis == 0 else indices
        offset = self.binary(body, 'add', self.binary(body, 'mul', outer,
                             self.const(body, node.shape[axis])), inner)
        address = self.binary(body, 'add', self.emit(body, 'idiv', 'i64', base,
                              self.const(body, 4)), offset)
        raw = getattr(self, 'input_rhs', None)
        if axis == 1 and raw is not None:
            slot, stride = raw
            row_stride = self.emit(body, 'stride', 'i64', slot=stride)
            col_stride = self.emit(body, 'stride', 'i64', slot=stride + 1)
            source = self.binary(body, 'add', self.binary(body, 'mul', outer, row_stride), inner)
            direct = self.binary(body, 'eq', col_stride, self.const(body, 1), 'bool')
            return self.emit(body, 'arm_packed_load', 'vf32', predicate, address, source, direct,
                             input=slot, splat=False, storage='f32')
        return self.emit(body, 'arm_workspace_load', 'vf32', predicate, address, splat=False)


class PackedWorkspaceOutput(WorkspaceOutput):
    def packing_operands(self):
        return []

    def workspace_base(self, body, base, unit=1, addend=0):
        if unit != 1 or addend or base not in (0, self.b_base):
            raise ValueError('unexpected packed-region workspace access')
        return self.operand_bases[0 if base == 0 else 1]


class WorkspaceInt8Lowerer(PackedWorkspaceOutput, SMEInt8Lowerer):
    pass


class WorkspaceFloat16Lowerer(PackedWorkspaceOutput, SMEFloat16Lowerer):
    pass


class WorkspaceBFloat16Lowerer(PackedWorkspaceOutput, SMEBFloat16Lowerer):
    pass


class RegionOperand:
    """Evaluate a batch's operand from the driver's existing typed snapshot."""

    def __init__(self, driver, operand, coordinates):
        self.driver, self.operand = driver, operand
        self.coordinates = coordinates
        self.lanes = driver.lanes

    def emit(self, *args, **kwargs):
        return self.driver.emit(*args, **kwargs)

    def vector_expression(self, node, indices, axis, predicate, body, cache):
        return self.driver.vector_expression(self.operand, (*self.coordinates, *indices),
            len(self.coordinates) + axis, predicate, body, cache)

    def packed_word(self, node, axis, outer, group, first_k, predicate, terms, body):
        if terms != (4 if node.dtype.value == 'i8' else 2) or self.coordinates:
            return None
        from .packed_reference_words import plan, emit
        selected = plan(self.driver, self.operand, axis)
        if selected is None:
            return None
        return emit(self.driver, selected, axis, outer, group, first_k, predicate, body)


def snapshot_view(node, materialized, evaluated=()):
    """Forward cheap views using only dependencies completed at this location."""
    def completed(token):
        pending = [token]
        while pending:
            value = pending.pop()
            if value in evaluated or value in materialized:
                continue
            if value.op in {'constant', 'memory_anchor'}:
                continue
            if value.op == 'memory_token':
                pending.append(value.args[0])
            elif value.op == 'after':
                pending.extend(value.args)
            else:
                return False
        return True

    while node not in materialized and node.op != 'input':
        if node.op == 'after':
            if not completed(node.args[0]):
                return False
            node = node.args[1]
            continue
        if node.op not in {'transpose', 'reshape', 'index', 'cast', 'broadcast_to'}:
            return False
        if node.op == 'reshape' and (tuple(s for s in node.shape if s != 1)
                                    != tuple(s for s in node.args[0].shape if s != 1)):
            return False
        node = node.args[0]
    return True


class RegionSMELowerer(SVEReductionLowerer):
    early_fp32_columns = True
    coalesce_shared_exports = True
    streamed_fp32_enabled = True
    # Qualified candidate; strict exp still regresses. Enable only internally
    # until the explicit approximation contract and mapped exports are ready.
    streamed_bfloat_enabled = False
    banked_columns_enabled = True
    bf16_column_banks_enabled = True
    converted_reads = False

    def __init__(self, kernel, schedule, target, *, block_plan=None, automatic=False):
        self.block_plan, self.automatic_blocks = block_plan, automatic
        self.active_block_region = None
        self.lowered_block_regions = []
        self.block_residencies = []
        self.emitted_block_matrices = {}
        self.lowering_decisions = []
        supported = {'matrix_engine', 'tile', 'workspace_reuse', 'state_rotation',
                     'regions', 'output_layout', 'tile_order', 'bf16_mode',
                     'k_pipeline', 'reduction_unroll', 'load_ahead', '_column_exports'}
        defaults = Schedule()
        for field in fields(schedule):
            if field.name not in supported and getattr(schedule, field.name) != getattr(defaults, field.name):
                raise NotImplementedError('structured SME does not support ' + field.name)
        target.require('sve', 'sve2', 'sme')
        if not target.sme_bits or not target.sve_bits:
            raise ValueError('structured SME requires verified SVE and SME lengths')
        dots = [n for n in kernel.semantic_nodes if n.op in {'matmul', 'batched_matmul'}]
        features = {'f32': 'sme-f32f32', 'i8': 'sme-i8i32',
                    'f16': 'sme-f16f32', 'bf16': 'sme-b16f32'}
        if not dots or any(n.args[0].dtype.value not in features for n in dots):
            raise NotImplementedError('unsupported structured SME matrix precision')
        if schedule.k_pipeline and not any(n.args[0].dtype.value != 'f32' for n in dots):
            raise NotImplementedError('structured SME k_pipeline requires packed matrix operands')
        if not schedule.k_pipeline and (schedule.reduction_unroll != 1 or schedule.load_ahead):
            raise NotImplementedError('structured SME reduction_unroll/load_ahead require k_pipeline')
        if schedule.bf16_mode != 'strict' and not any(n.args[0].dtype.value == 'bf16' for n in dots):
            raise ValueError('sme-standard numerics require a BF16 matrix product')
        for dtype in {n.args[0].dtype.value for n in dots}:
            target.require(features[dtype])
            if dtype == 'bf16' and schedule.bf16_mode != 'sme-standard':
                raise ValueError('BF16 SME requires explicit bf16_mode="sme-standard"; strict BF16 uses scalar/SVE')
        self.matrix_schedule = Schedule(matrix_engine='sme', tile=schedule.tile,
                                        tile_order=schedule.tile_order, bf16_mode=schedule.bf16_mode)
        vector = Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1),
            workspace_reuse=schedule.workspace_reuse, state_rotation=schedule.state_rotation,
            regions=schedule.regions, output_layout=schedule.output_layout)
        super().__init__(kernel, vector, target)
        self.original_schedule = schedule
        self.resident_matrices = {}
        self.packing_once, self.packing_first = frozenset(), None
        self.read_layouts, self.packed_read_operands = {}, {}
        self.packed_capture_paths = []
        self.incoming_packed_operands, self.incoming_packed_paths = {}, []
        self.packed_capture_names = frozenset()
        self.packing_read = None
        self.row_epilogue = None
        self.packing_consumers, self.packing_outputs = {}, frozenset()
        self.packing_completed_reads = set()
        self.compact_operands, self.compact_filling = {}, {}
        self.fp32_panel_choices, self.fp32_panel_operands = {}, {}
        self.retained_fp32_left = {}
        self.retained_packed_right = {}
        self.block_panel_widths = {}
        # Shared-plan subclasses configure their own recorded layout policy.
        if type(self) is RegionSMELowerer and automatic:
            from .fp32_stream_policy import private_map_budget
            threshold = private_map_budget(kernel, target, automatic=automatic)
            if threshold is not None:
                self.private_map_threshold = threshold
                self.mapped_epilogues_enabled = True
                self.fp32_stream_policy = True
                self.wide_column_banks_enabled = True
                self.fp32_map_pipeline_enabled = block_plan is None or block_plan.policy.pipeline != 1

    def copy_operand(self, operand):
        # Read the original binding even though the destination is now reserved.
        source = replace(operand)
        if operand in self.inputs:
            self.inputs[source] = self.inputs[operand]
            self.strides[source] = self.strides[operand]
        return self.copy_to_materialized(source, operand)

    def copy_to_materialized(self, source, destination):
        from .region_transpose import lower
        result = lower(self, source, destination)
        if result is not None:
            return result
        return super().copy_to_materialized(source, destination)

    def reuse_capture(self, parameter, source, *, scalar=False):
        if not scalar and parameter.op == 'input' and parameter.attr('name') in self.packed_capture_names:
            return True
        return super().reuse_capture(parameter, source, scalar=scalar)

    def lower_loop(self, node):
        from .control_flow import loop_key
        previous = (self.incoming_packed_operands, self.incoming_packed_paths,
                    self.packed_capture_names)
        key = loop_key(node)
        paths = [(path, operand, slot) for path, operand, slot in self.packed_capture_paths
                 if path[0][0] == key]
        self.incoming_packed_operands = {operand: slot for path, operand, slot in paths if len(path) == 1}
        self.incoming_packed_paths = [(path[1:], operand, slot) for path, operand, slot in paths if len(path) > 1]
        self.packed_capture_names = frozenset(path[0][1] for path, _, _ in paths)
        try:
            return super().lower_loop(node)
        finally:
            (self.incoming_packed_operands, self.incoming_packed_paths,
             self.packed_capture_names) = previous

    def loop_invariants(self, nodes, leaders, moving, *, max_trips=None):
        if self.block_plan is not None and self.block_plan.policy.reuse == 'none':
            return frozenset()
        once = super().loop_invariants(nodes, leaders, moving, max_trips=max_trips)
        if not self.region_vectorize or (max_trips is not None and max_trips <= 1):
            return once
        from .region_operands import invariant_snapshot_views
        # Grouped products retain distinct left layouts. Other batched paths
        # may retain only operands that are uniform across their batch domain.
        operands = invariant_snapshot_views(nodes, leaders, moving, self.materialized, include_fp32=True)
        # A retained product proves both complete operand expressions invariant,
        # including pure arithmetic beyond the snapshot-view packing proof.
        # Keep their preparation at the first executed use as well.
        present = set(nodes)
        operands |= frozenset(a for entry in self.resident_matrices.values() if entry.reuse_product
                              and entry.product in present for a in entry.product.args)
        return once | operands

    def materialize_nodes(self, nodes, *, once=(), first=None, available=(), force=(), outputs=(),
                          destinations=(), inplace_destinations=()):
        from .packed_reads import read_layouts
        from .region_operands import operand_consumers
        nodes, outputs, available = tuple(nodes), tuple(outputs), tuple(available)
        previous_block_region = self.active_block_region
        previous_streamed = getattr(self, 'streamed_matrix_products', set())
        self.streamed_matrix_products = set()
        if self.block_plan is not None:
            from .block_planner import plan_nodes
            self.active_block_region = plan_nodes(nodes, outputs, self.block_plan.resources,
                self.original_schedule, self.block_plan.policy, automatic=self.automatic_blocks)
            present = set(nodes)
            nodes = tuple(self.active_block_region.region.values[i].node
                          for i in self.active_block_region.order
                          if self.active_block_region.region.values[i].node in present)
            self.lowered_block_regions.append(self.active_block_region.to_dict())
        previous = self.packing_once, self.packing_first, self.read_layouts, self.packed_read_operands
        previous_paths = self.packed_capture_paths
        previous_names = self.packed_capture_names
        incoming = self.incoming_packed_operands, self.incoming_packed_paths
        previous_uses = self.packing_consumers, self.packing_outputs
        previous_reads = self.packing_completed_reads
        previous_compact = self.compact_operands, self.compact_filling
        previous_panels = self.fp32_panel_choices, self.fp32_panel_operands
        previous_left = self.retained_fp32_left
        previous_right = self.retained_packed_right
        previous_widths = self.block_panel_widths
        from .fp32_panel_reads import plan
        self.fp32_panel_choices = (plan((n for n in nodes if n not in available), outputs,
            self.matrix_schedule.tile) if self.region_vectorize else {})
        self.fp32_panel_operands = {}
        self.retained_fp32_left = {}
        self.retained_packed_right = {}
        self.compact_operands, self.compact_filling = {}, {}
        self.packing_completed_reads = set(previous_reads)
        self.packing_consumers, self.packing_outputs = operand_consumers(nodes), frozenset(outputs)
        self.packing_once, self.packing_first = frozenset(once), first
        self.read_layouts = read_layouts((n for n in nodes if n not in available), outputs,
                                       region_for=self.loop_body, converted=self.converted_reads) if self.region_vectorize else {}
        if self.block_plan is not None and self.region_vectorize:
            from .block_planner import storage_choices
            storage = storage_choices(nodes, outputs, available, self.product_schedule,
                self.block_plan.policy, region_for=self.loop_body, converted_reads=self.converted_reads)
            self.read_layouts, self.fp32_panel_choices = storage.packed_reads, storage.fp32_panels
            self.block_panel_widths = storage.panel_widths
        self.packed_read_operands = dict(self.incoming_packed_operands)
        self.packed_capture_paths = list(self.incoming_packed_paths)
        self.incoming_packed_operands, self.incoming_packed_paths = {}, []
        self.packed_capture_names = frozenset()
        try:
            return super().materialize_nodes(nodes, once=once, first=first, available=available, force=force,
                outputs=outputs, destinations=destinations, inplace_destinations=inplace_destinations)
        finally:
            self.active_block_region = previous_block_region
            self.streamed_matrix_products = previous_streamed
            self.packing_once, self.packing_first, self.read_layouts, self.packed_read_operands = previous
            self.packed_capture_paths = previous_paths
            self.packed_capture_names = previous_names
            self.incoming_packed_operands, self.incoming_packed_paths = incoming
            self.packing_consumers, self.packing_outputs = previous_uses
            self.packing_completed_reads = previous_reads
            self.compact_operands, self.compact_filling = previous_compact
            self.fp32_panel_choices, self.fp32_panel_operands = previous_panels
            self.retained_fp32_left = previous_left
            self.retained_packed_right = previous_right
            self.block_panel_widths = previous_widths

    def vector_expression(self, node, indices, axis, predicate, body, cache):
        if node is self.packing_read:
            from .sve_reference import read_vector
            return read_vector(self, node, indices, axis, predicate, body)
        return super().vector_expression(node, indices, axis, predicate, body, cache)

    def packed_child(self, node):
        if self.row_epilogue is not None and self.row_epilogue.product is node:
            plan = self.row_epilogue
            return plan.child, plan.left, plan.right
        a, b = node.args
        left, right = input_tensor('left', a.shape[-2:], a.dtype), input_tensor('right', b.shape[-2:], b.dtype)
        cls = {'i8': WorkspaceInt8Lowerer, 'f16': WorkspaceFloat16Lowerer,
               'bf16': WorkspaceBFloat16Lowerer}[a.dtype.value]
        child = cls(Kernel('region_matrix', left @ right), self.product_schedule(node), self.target)
        child.value = self.value
        return child, left, right

    def lower_masked_memory(self, node):
        body = self.lower_packing_memory(node)
        # Record emitted reads, not merely reserved slots for future producers.
        if node.op == 'memory_read' and node in self.materialized:
            self.packing_completed_reads.add(node)
        return body

    def lower_packing_memory(self, node):
        from .sve_reference import read_supported, _version_operands
        from .sme_operand_fusion import pack_word_expression
        demand = self.read_layouts.get(node)
        if demand is None or not read_supported(self, node):
            return super().lower_masked_memory(node)
        if demand.captures and any(policy.vectorize is False for policy in self.region_policies.values()):
            return super().lower_masked_memory(node)
        child, left, right = self.packed_child(demand.matrix)
        size = (child.a_bytes, child.b_bytes)[demand.axis]
        # Earlier packing extends the padded representation's lifetime.
        # Keep the ordinary widened snapshot when it occupies fewer bytes.
        element_bytes = 2 if demand.captures and node.dtype.value in {'f16', 'bf16'} else 4
        if size > element_bytes * math.prod(node.shape):
            return super().lower_masked_memory(node)
        slot = self.reserve_workspace(size)
        body = []
        self.expression(node.args[0], (), body, {})
        body.append(Instruction('workspace_begin', attrs={'buffer': slot, 'packed_read': True}))
        base = self.workspace_base(body, slot)
        child.operand_bases = (base, base)
        previous = self.packing_read
        self.packing_read = node
        try:
            from .packing_scalars import retain
            with retain(self, node, body):
                from .sve_packed_reads import pack
                packed = pack(self,child,demand.value,demand.axis,(0,child.b_base)[demand.axis])
                if packed is None:
                    from .interleaved_reads import pack as interleave
                    packed = interleave(self,child,demand.value,demand.axis,(0,child.b_base)[demand.axis])
                body += packed if packed is not None else pack_word_expression(child,
                    (left,right)[demand.axis],demand.axis,(0,child.b_base)[demand.axis],
                    evaluator=RegionOperand(self,demand.value,()))
        finally:
            self.packing_read = previous
        self.region_values[node] = self.const(body, 0, 'i32')
        for operand in demand.operands:
            self.packed_read_operands[operand] = slot
        self.packed_capture_paths.extend((path, operand, slot) for path, operand in demand.captures)
        from .preparation_work import mark
        return mark(_version_operands(self, body))

    def register_loop_states(self, region, current, moving, condition=None, *, max_trips=None):
        from .region_accumulators import plan
        if self.resident_matrices or not self.region_vectorize:
            return None
        if self.block_plan is not None:
            from .block_planner import resident_states
            registers = resident_states(region, self.block_plan.resources, self.block_plan.policy, condition)
        else:
            registers = plan(region, self.target.sme_bits // 32, condition)
        if registers is None or not registers.states <= set(moving):
            return None
        if self.block_plan is not None and not self.automatic_blocks:
            lanes = self.target.sme_bits // 32
            if any(tuple((s + lanes - 1) // lanes * lanes for s in e.product.shape)
                   != self.matrix_schedule.tile[:2] for e in registers.entries):
                return None
        slots = [current[i] for i in registers.states]
        if any(s is None for s in slots) or len(set(slots)) != len(slots):
            return None
        from .za_product_reuse import configure
        if max_trips is None or max_trips > 1:
            configure(self, region, registers)
            if condition is None:
                from .za_integer_recurrence import configure as fold_integer
                fold_integer(region, registers)
        registers.current = tuple(current)
        self.block_residencies.append([dict(state=e.state, tiles=list(e.tiles), partials=list(e.partials),
                                           **({'invariant_product': True} if e.reuse_product else {}),
                                           **({'folded_integer_recurrence': True} if e.fold_integer else {}))
                                      for e in registers.entries])
        return registers

    def product_schedule(self, node):
        selected = self._product_schedule(node)
        self.emitted_block_matrices[node] = dict(shape=list(node.shape), dtype=node.args[0].dtype.value,
            tile=list(selected.tile), pipeline_depth=selected.load_ahead + 1 if selected.k_pipeline else 1,
            za_resident=node in self.resident_matrices)
        return selected

    def _product_schedule(self, node):
        current = (getattr(self, 'streamed_bfloat_current', None)
                   or getattr(self, 'streamed_fp32_current', None))
        if current is not None and current[0] is node:
            return replace(self.matrix_schedule, tile=(self.lanes, 4 * self.lanes, self.matrix_schedule.tile[2]))
        if self.active_block_region is not None and self.automatic_blocks and node not in self.resident_matrices:
            from .block_planner import region_schedule
            selected = region_schedule(self.active_block_region.matrix_for(node), self.matrix_schedule)
            shared = getattr(self, 'shared_slots', {})
            if (self.block_plan.policy.pipeline == 'auto' and selected.k_pipeline
                    and node.args[0].shape[-1] < 4 * selected.tile[2]
                    and any(self.packed_read_operands.get(operand) in shared for operand in node.args)):
                selected = replace(selected, k_pipeline=False, reduction_unroll=1, load_ahead=0)
            return selected
        if node not in self.resident_matrices:
            from .region_pipeline import eligible
            requested = self.original_schedule
            if requested.k_pipeline and eligible(node, self.matrix_schedule, self.target):
                return replace(self.matrix_schedule, k_pipeline=True,
                               reduction_unroll=requested.reduction_unroll,
                               load_ahead=requested.load_ahead)
            return self.matrix_schedule
        lanes = self.target.sme_bits // 32
        rows, columns = (((s + lanes - 1) // lanes) * lanes for s in node.shape)
        return replace(self.matrix_schedule, tile=(rows, columns, self.matrix_schedule.tile[2]))

    def matrix_stream(self, child, node, args):
        from .region_accumulators import specialize, transfer
        from .grid_shared_float import configure_panels
        configure_panels(self, child, node)
        panel = self.fp32_panel_operands.get(node.args[1])
        if panel is not None:
            child.fp32_panel_width = panel[1]
        from .consumer_matrix_stream import emit
        streamed = emit(self, child, node)
        if streamed is not None:
            return streamed
        entry = self.resident_matrices.get(node)
        attrs = {'bf16_mode': 'sme-standard'} if node.args[0].dtype.value == 'bf16' else {}
        if entry is None:
            if self.row_epilogue is not None and self.row_epilogue.product is node:
                args = tuple(dict.fromkeys((*args, *self.row_epilogue.captures)))
            packing, sources = getattr(child, 'region_za_packing', ([], ()))
            args = tuple(dict.fromkeys((*args, *sources)))
            return [Instruction('arm_stream', args=args, attrs=attrs, body=packing + child.lower())]
        rewrite = specialize(child, entry)
        inner = rewrite(child.lower())
        prefix = []
        if entry.fold_integer:
            # Compute once in the state's ZA tiles. The original state stays
            # live in workspace and is merged with count * product on exit.
            assert self.packing_first is not None
            return [Instruction('if', args=(self.packing_first,),
                attrs={'invariant_product': True, 'folded_integer_recurrence': True},
                body=[Instruction('arm_stream', args=args, attrs={'shared_za': True}, body=inner)])]
        if entry.reuse_product and self.packing_first is not None:
            # Keep the first executed product lazy (zero-trip loops do not
            # compute it). Only the product is guarded; ordered state additions
            # still run on every iteration with the caller's floating mode.
            first = self.cast(prefix, self.packing_first, 'i64')
            test = []
            active = self.emit(test, 'ne', 'bool', first, self.const(test, 0))
            compute = [Instruction('arm_tile', args=args, attrs=attrs, body=inner)] if attrs else inner
            inner = test + [Instruction('if', args=(active,), attrs={'invariant_product': True,
                **({'shared_invariant_product': True} if entry.shared_product else {})}, body=compute)]
            args = (*args, first)
            attrs = {}
        if not entry.integer or entry.reuse_product:
            merge = transfer(self, entry, None, merge=True)
            if attrs:
                # Keep FPCR restoration between closed calls, without leaving SM.
                inner = [Instruction('arm_tile', args=args, attrs=attrs, body=inner),
                         Instruction('arm_tile', body=merge)]
            else:
                inner += merge
        return prefix + [Instruction('arm_stream', args=args, attrs={'shared_za': True}, body=inner)]

    def begin_matrix_output(self, node):
        # Fused exports own their lifetimes, including read-before-write state.
        # Their product slot is only a placeholder, not a complete overwrite.
        if self.row_epilogue is not None and self.row_epilogue.product is node:
            return []
        return [self.workspace_begin(node)]

    def invariant_fp32_layout(self, operand, instructions):
        """Prepare a proven private invariant at its first executed use."""
        if (operand.dtype.value == 'f32' and operand in self.packing_once
                and self.packing_first is not None):
            return [Instruction('if', args=(self.packing_first,), body=instructions,
                                attrs={'invariant_packing': True})]
        return instructions

    def materialize_matrix(self, node):
        from .packed_right_reuse import advance
        advance(self, node)
        from .region_operands import fused_snapshot_operand
        from .private_matrix_view import plan, fp32_base
        if not self.region_vectorize:
            return None
        if not math.prod(node.shape):
            return []
        body = []
        from .fp32_operand import prepare
        prepared = prepare(self, node)
        if prepared is not None:
            body, left_base = prepared
        from .consumer_fp32 import snapshot_base
        direct = ([snapshot_base(self, operand, axis) for axis, operand in enumerate(node.args)]
                  if node.args[0].dtype.value == 'f32' else [None, None])
        if prepared is not None:
            direct[0] = left_base
        rhs = node.args[1]
        input_rhs = (direct[1] is None and node.op == 'matmul' and rhs.op == 'input'
                     and rhs.dtype.value == 'f32' and len(rhs.shape) == 2 and rhs.shape[1] > 1
                     and node.args[0] is not rhs and not self.resident_matrices and self.row_epilogue is None
                     and not has_region_products(self.kernel))
        if input_rhs:
            base, order, panel = self.register_view(rhs, 1)
            if order != (0, 1) or panel:
                input_rhs = False
            else:
                direct[1] = base * 4
        private, private_bases = {}, {}
        if (not node.shape[:-2] and self.target.sve_bits == self.target.sme_bits
                and node.args[0].dtype.value in {'f32', 'f16', 'bf16'}):
            for axis, operand in enumerate(node.args):
                view = plan(self, operand, axis) if direct[axis] is None else None
                if view is not None:
                    private[axis] = view
                    if operand.dtype.value == 'f32':
                        private_bases[axis] = fp32_base(self, operand, axis, view, body)
        for operand in dict.fromkeys(node.args):
            if all(direct[i] is not None or i in private
                   for i, value in enumerate(node.args) if value is operand):
                continue
            if operand in self.packed_read_operands or operand in self.compact_operands:
                continue
            if node.args[0].dtype.value != 'f32' and (snapshot_view(
                    operand, self.materialized, self.region_values)
                    or fused_snapshot_operand(self, operand, node)):
                continue
            if operand not in self.materialized:
                if operand.dtype.value == 'f32' and self.reuse_capture(operand, operand):
                    continue
                self.reserve_materialized(operand)
                body += self.invariant_fp32_layout(operand, self.copy_operand(operand))
        a, b = node.args
        from .fp32_operand import left_cache
        left_key, retained_left = left_cache(self, a)
        from .preparation_work import mark
        if a.dtype.value != 'f32':
            return mark(body) + self.packed_matrix(node, private)
        # Base SME has no vector gather. Convert the row-major left operand
        # outside streaming mode so both outer-product vectors load contiguously.
        if direct[0] is None and 0 not in private_bases:
            if left_key in retained_left:
                direct[0] = retained_left[left_key]
            else:
                packed_left = a.transpose(*range(len(a.shape) - 2), len(a.shape) - 1, len(a.shape) - 2)
                self.reserve_materialized(packed_left)
                body += self.invariant_fp32_layout(a, self.copy_to_materialized(replace(packed_left), packed_left))
                direct[0] = self.materialized[packed_left][0]
                retained_left[left_key] = direct[0]
        if direct[1] is None and 1 not in private_bases:
            direct[1] = self.materialized[b][0]
        body = mark(body)
        bases = [private_bases[i] if i in private_bases else self.workspace_base(body, slot)
                 for i, slot in enumerate(direct)]
        output = self.workspace_base(body, self.materialized[node][0])
        batch_body, batch = [], self.value('i64')
        coords = self.unravel(node.shape[:-2], batch, batch_body)
        actual_bases = []
        for operand, base in zip(node.args, bases):
            coordinates = self.broadcast_indices(batch_body, coords, operand.shape[:-2])
            index = self.linear_offset(operand.shape[:-2], coordinates, batch_body)
            displacement = self.binary(batch_body, 'mul', index,
                                       self.const(batch_body, math.prod(operand.shape[-2:]) * 4))
            actual_bases.append(self.binary(batch_body, 'add', base, displacement))
        displacement = self.binary(batch_body, 'mul', batch,
                                   self.const(batch_body, math.prod(node.shape[-2:]) * 4))
        actual_output = self.binary(batch_body, 'add', output, displacement)
        left, right = input_tensor('left', a.shape[-2:]), input_tensor('right', b.shape[-2:])
        child = (self.row_epilogue.child if self.row_epilogue is not None and self.row_epilogue.product is node
                 else WorkspaceMatrixLowerer(Kernel('region_matrix', left @ right),
                                             self.product_schedule(node), self.target))
        child.counter = self.counter
        child.operand_bases, child.output_base = actual_bases, actual_output
        if input_rhs:
            child.input_rhs = self.inputs[rhs], self.strides[rhs]
        # Allocate merge instructions in the same SSA namespace as the driver.
        if node in self.resident_matrices or self.row_epilogue is not None:
            child.value = self.value
        streams = self.matrix_stream(child, node, (*actual_bases, actual_output))
        if node not in self.resident_matrices and self.row_epilogue is None:
            self.counter = child.counter
        batch_body += streams
        body += [*self.begin_matrix_output(node), Instruction('for',
                    attrs={'iv': batch, 'extent': math.prod(node.shape[:-2])}, body=batch_body)]
        return body

    def packed_matrix(self, node, private_views=None):
        from .shared_batch_rows import lower
        grouped = lower(self, node)
        if grouped is not None:
            return grouped
        from .sme_operand_fusion import pack_word_expression
        a, b = node.args
        child, left, right = self.packed_child(node)
        # One SSA namespace and one workspace owner across packing and compute.
        child.value = self.value
        from .packed_right_reuse import select
        right_key, right_cache = select(self, node, child)
        prepared_right = right_cache.get(right_key)
        scratch = [prepared_right if axis == 1 and prepared_right is not None
                   else self.packed_read_operands[operand] if operand in self.packed_read_operands
                   else self.reserve_workspace(size)
                   for axis, (operand, size) in enumerate(zip((a, b), (child.a_bytes, child.b_bytes)))]
        prefix, batch_body, batch = [], [], self.value('i64')
        coords = self.unravel(node.shape[:-2], batch, batch_body)
        shared_batch = {axis for axis, operand in enumerate((a, b))
                        if math.prod(node.shape[:-2]) > 1 and math.prod(operand.shape[:-2]) == 1
                        and operand not in self.packed_read_operands}
        if self.block_plan is not None and self.block_plan.policy.reuse == 'none':
            shared_batch = set()
        bases_body = prefix if shared_batch else batch_body
        child.operand_bases = [self.workspace_base(bases_body, base) for base in scratch]
        stream_packing, stream_sources = [], []
        for axis, operand in enumerate((a, b)):
            if operand in self.packed_read_operands or axis == 1 and prepared_right is not None:
                continue
            target_body = prefix if axis in shared_batch else batch_body
            coordinates = (tuple(self.const(target_body, 0) for _ in operand.shape[:-2])
                           if axis in shared_batch else
                           self.broadcast_indices(batch_body, coords, operand.shape[:-2]))
            evaluator = RegionOperand(self, operand, coordinates)
            packing = [Instruction('workspace_begin', attrs={'buffer': scratch[axis]})]
            from .region_za_packing import snapshot, pack
            view = (private_views or {}).get(axis)
            if view is not None:
                from .private_matrix_view import address, PrivateOperand
                source = address(self, view, target_body)
                if view.transposed == (axis == 1):
                    stream_sources.append(source)
                    stream_packing += packing + pack(self, child, operand, axis,
                        (0, child.b_base)[axis], source,
                        'compact_pairs' if view.paired else view.convert)
                    continue
                evaluator = PrivateOperand(self, operand, view, source)
            private = (snapshot(self, operand, axis) if not node.shape[:-2]
                       and view is None and axis not in shared_batch
                       and operand not in self.packing_once else None)
            if private is not None:
                source = self.workspace_base(target_body, private[0])
                stream_sources.append(source)
                stream_packing += packing + pack(self, child, operand, axis,
                    (0, child.b_base)[axis], source, private[1])
                continue
            packing += pack_word_expression(child, (left, right)[axis], axis,
                (0, child.b_base)[axis], evaluator=evaluator)
            if (operand in self.packing_once and self.packing_first is not None
                    and math.prod(operand.shape[:-2]) == 1):
                target_body.append(Instruction('if', args=(self.packing_first,), body=packing,
                                               attrs={'invariant_packing': True}))
            else:
                target_body += packing
        output = self.workspace_base(batch_body, self.materialized[node][0])
        displacement = self.binary(batch_body, 'mul', batch,
                                   self.const(batch_body, math.prod(node.shape[-2:]) * 4))
        child.output_base = self.binary(batch_body, 'add', output, displacement)
        child.region_za_packing = stream_packing, tuple(stream_sources)
        batch_body += self.matrix_stream(child, node, (*child.operand_bases, child.output_base))
        if right_key is not None:
            right_cache[right_key] = scratch[1]
        return [*self.begin_matrix_output(node), *prefix, Instruction('for',
            attrs={'iv': batch, 'extent': math.prod(node.shape[:-2])}, body=batch_body)]

    def lower(self):
        program = super().lower()
        return replace(program, schedule=self.original_schedule, sve_bits=self.target.sve_bits,
                       lowering_decisions=tuple(self.lowering_decisions),
                       block_plan=dict(regions=self.lowered_block_regions, za_states=self.block_residencies,
                                       matrices=list(self.emitted_block_matrices.values())))


def lower_region_sme(kernel, schedule, target, *, block_plan=None, automatic=False):
    if block_plan is not None:
        return RegionSMELowerer(kernel, schedule, target,
                               block_plan=block_plan, automatic=automatic).lower()
    from .reduction_layout import orient_reduction_planes, has_direct_packing
    oriented = orient_reduction_planes(kernel)
    if oriented is not kernel:
        try:
            program = RegionSMELowerer(oriented, schedule, target).lower()
        except (NotImplementedError, ValueError):
            program = None
        if program is not None and has_direct_packing(program):
            return program
    return RegionSMELowerer(kernel, schedule, target).lower()
