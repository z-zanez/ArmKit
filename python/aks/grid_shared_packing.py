"""Invocation-shared packed reads: legality analysis and internal stage lowering."""
from dataclasses import dataclass, replace
import math

from .ir import Kernel, input_tensor
from .access import input_accesses
from .control_flow import loop_key, loop_region
from .grid_intervals import Bounds, evaluate
from .masked_bounds import in_bounds
from .packed_reads import PackedRead, read_layouts
from .reference_views import reference_root
from .region_sme import RegionSMELowerer


@dataclass(frozen=True)
class SharedGridPacking:
    grid: tuple
    reads: tuple
    preparations: tuple
    computation: object
    shared_bytes: int
    private_stride: int
    domain_axes: tuple = ()
    domain_bytes: int = 0
    coalesced: bool = False
    layout_work: dict | None = None
    transient_prefix: bool = False
    resident_products: bool = False
    resident_lifetimes: bool = False
    domain_partition: tuple = ()
    preparation_guards: tuple = ()
    exclusive_storage: bool = False

    @property
    def domain_count(self):
        return math.prod(self.grid[a] for a in self.domain_axes) * (
            self.domain_partition[1] if self.domain_partition else 1)

    def resources(self, workers):
        """Deterministic storage/work estimates; no timing or input-data profiling."""
        if type(workers) is not int or workers < 1:
            raise ValueError('shared packing needs a positive worker count')
        tasks = math.prod(self.grid)
        slots = self.domain_count if self.domain_axes else tasks
        private = min(slots, workers) * self.private_stride
        ordinary = sum(read.bytes * read.trips * tasks for read in self.reads)
        partitions = self.domain_partition[1] if self.domain_partition else 1
        prepared = sum(read.bytes * math.prod(read.grid) for read in self.reads) * partitions
        # Public workspaces need only ABI alignment; reserve the worst-case
        # displacement needed for 64-byte shared and private packed storage.
        aligned_shared = (self.shared_bytes + 63) // 64 * 64
        result = dict(shared_bytes=self.shared_bytes, private_bytes=private,
            workspace_bytes=63 + aligned_shared + private,
            preparation_tasks=sum(math.prod(read.grid) for read in self.reads) * partitions,
            preparation_domains=len({read.grid for read in self.reads}),
            compute_tasks=tasks, unshared_packed_bytes=ordinary,
            prepared_packed_bytes=prepared, avoided_packed_bytes=ordinary-prepared)
        if self.layout_work is not None:
            low, high = self.layout_work['lower'], self.layout_work['upper']
            prepared_layout = sum(read.bytes * math.prod(read.grid) for read in self.reads if read.layout is not None) * partitions
            result.update(layout_work=self.layout_work,
                layout_use_bytes_lower=low*tasks,
                layout_use_bytes_upper=None if high is None else high*tasks,
                prepared_layout_bytes=prepared_layout,
                avoided_layout_bytes_lower=low*tasks-prepared_layout)
        if self.domain_partition:
            result.update(owner_tasks=self.domain_count, partition_axis=self.domain_partition[0],
                          partitions=partitions, owner_working_bytes=self.private_stride)
        return result

    def selection(self, workers, *, private_cache_bytes, workspace_limit):
        """Conservative static policy qualified by paired whole-grid measurements."""
        resources = self.resources(workers)
        if type(workspace_limit) is not int or workspace_limit < 0:
            raise ValueError('shared packing requires a nonnegative workspace budget')
        reason = None
        if type(private_cache_bytes) is not int or private_cache_bytes <= 0:
            reason = 'unknown private cache capacity'
        elif resources['workspace_bytes'] > workspace_limit:
            reason = 'workspace budget'
        elif resources['compute_tasks'] < 4 * workers:
            reason = 'insufficient independent computation'
        elif self.domain_partition:
            if self.private_stride > private_cache_bytes * 3 // 4:
                reason = 'owner working set exceeds cache budget'
            elif self.domain_count < workers:
                reason = 'insufficient owner parallelism'
            elif resources['compute_tasks'] < 2 * self.domain_count:
                reason = 'insufficient reuse per owner'
            elif resources['avoided_packed_bytes'] < private_cache_bytes * workers:
                reason = 'insufficient owner amortization'
        elif resources['avoided_packed_bytes'] < 4 * private_cache_bytes * workers * resources['preparation_domains']:
            # An owner that keeps the entire working set resident amortizes
            # preparation once the proven layout savings cover a fill per owner.
            resident_reuse = (self.domain_axes and self.domain_count >= 2 * workers
                              and self.private_stride <= private_cache_bytes * 3 // 4
                              and resources.get('avoided_layout_bytes_lower', 0)
                              >= self.private_stride * self.domain_count)
            if not resident_reuse:
                reason = 'insufficient amortized packing work'
        return dict(selected=reason is None, reason=reason, **resources)


def lower(kernel, schedule, target, grid, *, domain_workers=None, domain_axes=(),
          _scalar_prefixes=True, _coalesce_preparations=True, _float_panels=True,
          _matrix_streams=True, _column_banks=True, _mapped_epilogues=True, _bf16_column_banks=True,
          _bfloat_streams=False, _fp32_stream_policy=True, _transient_prefix=False,
          _resident_products=False, _exclusive_storage=False, _converted_reads=True,
          _guarded_bf16_extrema=True, _early_fp32_columns=True, _coalesce_shared_exports=True, _elementwise_map_masks=True,
          _transpose_panels=True, _wide_bfloat_columns=True):
    """Build internal stages after proving invocation-local read hoisting legal."""
    source_kernel = kernel
    from .grid_context import validate_grid
    grid = validate_grid(grid)
    if schedule.matrix_engine != 'sme' or schedule.threads != 1:
        return None
    from .arm_pipeline import plan_arm_request, describe_block_program
    requested = schedule
    if requested._block_policy is not None and requested._block_policy.reuse != 'auto':
        return None
    schedule, block_plan, automatic = plan_arm_request(kernel, schedule, target)
    kernel = block_plan.kernel
    domains = bool(domain_workers or domain_axes)
    records = plan(kernel, grid, floating=domains, converted=_converted_reads)
    if not records:
        return None
    from .grid_shared_domain import common_axes
    axes = common_axes(grid, records, domain_workers) if domain_workers else tuple(domain_axes)
    if axes and not set(axes).issubset(common_axes(grid, records, 1, minimum=1)):
        raise ValueError('invalid shared-read domain axes')
    if domains and not axes:
        records = plan(kernel, grid, converted=_converted_reads)
        if not records:
            return None
    if _scalar_prefixes:
        from .grid_scalar_prefix import extend
        records = extend(kernel, grid, records, axes)
    if _float_panels:
        from .grid_shared_float import panel_width
        for record in records:
            record.float_panel_width = panel_width(record, target)
    compute, size, stride, layout_work, transient, exclusive_storage = _consumer(block_plan.kernel, schedule, target, grid, records,
                                     block_plan=block_plan, automatic=automatic, domain_axes=axes,
                                     coalesce=bool(axes) and _coalesce_preparations,
                                     matrix_streams=_matrix_streams, column_banks=_column_banks,
                                     mapped_epilogues=_mapped_epilogues, bf16_column_banks=_bf16_column_banks,
                                     guarded_bf16_extrema=_guarded_bf16_extrema, early_fp32_columns=_early_fp32_columns,
                                     coalesce_shared_exports=_coalesce_shared_exports, elementwise_map_masks=_elementwise_map_masks,
                                     transpose_panels=_transpose_panels, wide_bfloat_columns=_wide_bfloat_columns,
                                     bfloat_streams=_bfloat_streams, fp32_stream_policy=_fp32_stream_policy,
                                     transient_prefix=_transient_prefix, resident_products=_resident_products,
                                     exclusive_storage=_exclusive_storage)
    compute = describe_block_program(compute, requested, block_plan, automatic)
    coalesced = any(record.duplicate for record in records)
    records = tuple(record for record in records if not record.duplicate)
    preparations = tuple(producer(record, schedule, target) for record in records)
    domain_bytes = (size + 63) // 64 * 64 if axes else 0
    from .vector_phases import walk
    resident_products = any(i.attrs.get('shared_invariant_product') for i in walk(compute.body))
    result = SharedGridPacking(grid, records, preparations, compute, 0 if axes else size,
                             stride + domain_bytes, axes, domain_bytes, coalesced, layout_work, transient,
                             resident_products, exclusive_storage=exclusive_storage)
    if exclusive_storage:
        from .grid_preparation_guards import attach
        from .grid_exclusive_storage import validate
        result = validate(attach(result, source_kernel, requested, target, grid))
    return result


@dataclass
class SharedRead:
    read: object
    layout: object
    value: object
    axes: tuple
    iteration: bool
    trips: int
    grid: tuple
    inputs: tuple
    scope: str | None = ''
    bytes: int = 0
    base: int = 0
    packing_schedule: object = None
    scalar_index: object = None
    scalar_program: object = None
    duplicate: bool = False
    float_panel_width: int = 0


def plan(kernel, grid, *, diagnostics=None, floating=False, converted=True):
    selected = _plan(kernel, grid, diagnostics=diagnostics, floating=floating, converted=converted)
    if selected:
        return selected
    if any(n.op == 'loop_result' and any(c.op == 'loop_result' for c in loop_region(n).nodes)
           for n in kernel.nodes):
        from .grid_nested_reads import plan as nested_plan
        from .grid_context import validate_grid
        return nested_plan(kernel, validate_grid(grid), diagnostics=diagnostics, floating=floating, converted=converted)
    return ()


def _plan(kernel, grid, *, diagnostics=None, floating=False, converted=True):
    if any(n.op == 'conditional_result' for n in kernel.nodes):
        from .grid_conditional_reads import plan as conditional_plan
        from .grid_context import validate_grid
        return conditional_plan(kernel, validate_grid(grid), diagnostics=diagnostics, floating=floating, converted=converted)
    loops = {loop_key(n): n for n in kernel.nodes if n.op == 'loop_result'}
    if not loops:
        # Use the same read identities as ArmVectorLowerer after canonicalization.
        from .transforms import common_subexpressions
        kernel = common_subexpressions(kernel)
        return _plan_loop(kernel, grid, None, diagnostics=diagnostics,
                          floating=floating, converted=converted)
    if len(loops) > 4:
        if diagnostics is not None:
            diagnostics.append(('loop count', len(loops)))
        return ()
    # Captures are rewritten during lowering, while the serialized body stays
    # stable. Ambiguous identical bodies retain ordinary private preparation.
    if len({n.attr('body') for n in loops.values()}) != len(loops):
        if diagnostics is not None:
            diagnostics.append('ambiguous loop scopes')
        return ()
    records = []
    for leader in loops.values():
        observed = tuple(n.attr('output_index') for n in kernel.nodes
                         if n.op == 'loop_result' and loop_key(n) == loop_key(leader))
        selected = _plan_loop(kernel, grid, leader, diagnostics=diagnostics,
                              floating=floating, observed=observed, converted=converted)
        if not selected:
            return ()
        records.extend(selected)
    return tuple(records)


def _pure_nested_body(body):
    """Inner loops may consume snapshots but cannot add hoisted read effects."""
    for node in body.semantic_nodes:
        if node.op == 'memory_write':
            return False
        if node.op != 'loop_result':
            continue
        count = node.args[0]
        if count.op != 'constant' or count.attr('value') <= 0:
            return False
        nested = loop_region(node)
        if any((n.op.startswith('memory_') and n.op not in {'memory_token', 'memory_anchor'})
               or n.op in {'assertion', 'while_result', 'conditional_result', 'floor_div', 'modulo'}
               or n.op.startswith('atomic_') for n in nested.semantic_nodes):
            return False
    return True


def _plan_loop(kernel, grid, leader, *, diagnostics=None, floating=False, observed=None, converted=True):
    def decline(reason):
        if diagnostics is not None:
            diagnostics.append(reason)
        return ()
    from .grid_context import validate_grid
    grid = validate_grid(grid)
    if not math.prod(grid):
        return decline('empty grid')
    nodes = tuple(kernel.semantic_nodes)
    if any(n.op in {'assertion', 'while_result', 'conditional_result'} or n.op.startswith('atomic_') for n in nodes):
        return decline('ordered or conditional effects')
    modes = {a.name: a for a in input_accesses(kernel)}
    if any(a.read and a.write for a in modes.values()):
        return decline('mutable input')
    body = kernel if leader is None else loop_region(leader)
    if leader is not None and not _pure_nested_body(body):
        return decline('nested loop or loop writes')
    coordinates = {n: Bounds(0, grid[int(n.attr('name').rsplit('_', 1)[1])]-1)
                   for n in kernel.inputs if n.attr('name').startswith('_aks_grid_id_')}
    iteration = input_tensor('_aks_shared_iteration', (), 'i32')
    captures = {} if leader is None else {
        f'capture_{i}': n for i, n in enumerate(leader.args[leader.attr('state_count')+1:])}
    mapping = {}

    def normalize(node):
        if node in mapping:
            return mapping[node]
        if node.op == 'after':
            result = normalize(node.args[1])
        elif node.op in {'memory_token', 'memory_anchor'}:
            from .ir import as_tensor
            result = as_tensor(0, 'i32')
        elif node.op == 'memory_read':
            from .ir import as_tensor
            result = replace(node, args=(as_tensor(0, 'i32'), *(normalize(a) for a in node.args[1:])))
        elif node.op in {'input', 'buffer_input'} and node.attr('name') in captures:
            result = normalize(captures[node.attr('name')])
        elif leader is not None and node.op == 'input' and node.attr('name') == 'iteration':
            result = iteration
        elif not node.args:
            result = node
        else:
            result = replace(node, args=tuple(normalize(a) for a in node.args))
        mapping[node] = result
        return result

    def span(node, env):
        if node in env:
            return env[node]
        if node.op == 'axis_extent':
            size = node.args[0].shape[node.attr('axis')]
            return Bounds(size, size) if type(size) is int else None
        return evaluate(node, [span(a, env) for a in node.args])

    trips = Bounds(1, 1) if leader is None else span(normalize(leader.args[0]), coordinates)
    if trips is None or trips.low != trips.high or trips.low <= 0:
        return decline(('nonconstant positive trip count', trips))
    env = coordinates if leader is None else {**coordinates, iteration: Bounds(0, trips.high-1)}
    # Hoisting is limited to programs with no source-level failing effects after
    # the ordinary binding guard. This includes nonselected reads and writes.
    for node in kernel.nodes if leader is None else (*kernel.nodes, *body.nodes):
        if node.op in {'floor_div', 'modulo'}:
            divisor = span(normalize(node.args[1]), env)
            if divisor is None or divisor.low <= 0 <= divisor.high:
                return decline(('division', divisor))
        if node.op not in {'memory_read', 'memory_write'}:
            continue
        source, index, mask = (normalize(node.args[i]) for i in (1, 2, -2))
        # Views preserve root storage, but bounds belong to the logical view.
        # Their validated coordinate maps are retained in the producer.
        if (reference_root(source).op != 'buffer_input'
                or not in_bounds(index, mask, math.prod(source.shape), bindings=env)):
            return decline(('reference bounds', node.op, source.op, source.shape))
    result = []
    read_nodes, read_outputs = body.nodes, body.outputs
    if observed is not None:
        from .loop_state import live_state_plan, state_plan
        count = leader.attr('state_count')
        leaders, _ = state_plan(body, leader.args[1:count + 1])
        live, read_nodes = live_state_plan(body, leaders, observed)
        read_outputs = tuple(body.outputs[i] for i in sorted(live))
    # Match lowering's live-state proof. A dead temporary carried by the source
    # frontend does not make its immutable read escape. The access and effect
    # checks above still cover the complete original body, including dead state.
    layouts = read_layouts(read_nodes, read_outputs, dtypes={'bf16', 'f16', 'i8', 'f32'},
                          floating_captures=True, converted=converted) if floating else read_layouts(
                              read_nodes, read_outputs, converted=converted)
    for read, layout in layouts.items():
        value = normalize(layout.value)
        graph = Kernel('shared_operand', value)
        if any(n.op in {'loop_result', 'while_result', 'conditional_result'} for n in graph.semantic_nodes):
            continue
        if sum(n.op == 'memory_read' for n in graph.nodes) != 1:
            continue
        inputs = graph.inputs
        if leader is not None and any(n.attr('name').startswith('state_') for n in inputs):
            continue
        source = normalize(read.args[1])
        root = reference_root(source)
        if root.op != 'buffer_input' or modes[root.attr('name')].write:
            continue
        axes = tuple(axis for axis in range(len(grid))
                     if any(n.attr('name') == f'_aks_grid_id_{axis}' for n in inputs))
        uses_iteration = leader is not None and iteration in inputs
        domain = tuple(grid[axis] for axis in axes) + ((trips.high,) if uses_iteration else ())
        if not domain:
            domain = (1,)
        if len(domain) > 3 or math.prod(grid) // max(1, math.prod(grid[a] for a in axes)) < 2:
            continue
        result.append(SharedRead(read, layout, value, axes, uses_iteration, trips.high, domain, inputs,
                                 scope=None if leader is None else leader.attr('body')))
    return tuple(result)


class SharedLowerer(RegionSMELowerer):
    def __init__(self, kernel, schedule, target, records, *, block_plan=None, automatic=False):
        super().__init__(kernel, schedule, target, block_plan=block_plan, automatic=automatic)
        self.converted_reads = any(r.layout is not None and r.read.dtype != r.value.dtype for r in records)
        self.shared_reads = {(r.scope, Kernel('shared_read', r.read).digest): r for r in records}
        self.shared_slots = {}
        self.shared_cost_sites = {}
        self.shared_loop_scope = None
        self.domain_axes = ()
        self.floating_capture_paths = []
        self.incoming_floating_paths = []
        self.incoming_floating_operands = {}
        self.floating_capture_names = frozenset()
        from .grid_scalar_prefix import initialize
        initialize(self, records, target)

    def loop_invariants(self, nodes, leaders, moving, *, max_trips=None):
        once = super().loop_invariants(nodes, leaders, moving, max_trips=max_trips)
        if (not self.domain_axes or not self.region_vectorize
                or (max_trips is not None and max_trips <= 1)
                or (self.block_plan is not None and self.block_plan.policy.reuse == 'none')):
            return once
        from .region_operands import invariant_snapshot_views
        return once | invariant_snapshot_views(nodes, leaders, moving, self.materialized, include_fp32=True)

    def copy_to_materialized(self, source, destination):
        view = source
        while view.op == 'after' and self.completed_capture_effect(view.args[0]):
            view = view.args[1]
        result = super().copy_to_materialized(source, destination)
        if (self.domain_axes and view.op == 'transpose' and view.dtype.value == 'f32'
                and len(view.shape) == 2 and view.attr('axes') == (1, 0)
                and source.shape == destination.shape and self.packing_first is not None
                and (destination in self.packing_once or view.args[0] in self.packing_once)):
            from .lowering import Instruction
            # Keep eager effects at each use; only the immutable private copy is retained.
            return [Instruction('if', args=(self.packing_first,),
                                attrs={'invariant_packing': True}, body=result)]
        return result

    def materialize_nodes(self, nodes, **kwargs):
        nodes = tuple(nodes)
        previous = getattr(self, 'floating_layouts', {}), getattr(self, 'shared_floating', {})
        paths = self.floating_capture_paths
        self.floating_layouts = read_layouts(nodes, kwargs.get('outputs', ()), dtypes={'f32'},
                                            region_for=self.loop_body, floating_captures=True)
        self.shared_floating = dict(self.incoming_floating_operands)
        self.floating_capture_paths = list(self.incoming_floating_paths)
        try:
            return super().materialize_nodes(nodes, **kwargs)
        finally:
            self.floating_layouts, self.shared_floating = previous
            self.floating_capture_paths = paths

    def reuse_capture(self, parameter, source, *, scalar=False):
        if not scalar and parameter.op == 'input' and parameter.attr('name') in self.floating_capture_names:
            return True
        return super().reuse_capture(parameter, source, scalar=scalar)

    def lower_loop(self, node):
        from .grid_scalar_prefix import lower_loop
        scalar = lower_loop(self, node)
        if scalar is not None:
            return scalar
        previous = self.shared_loop_scope
        incoming = self.incoming_floating_paths, self.incoming_floating_operands, self.floating_capture_names
        paths = [(path, operand, layout) for path, operand, layout in self.floating_capture_paths
                 if path[0][0] == loop_key(node)]
        self.incoming_floating_paths = [(path[1:], operand, layout) for path, operand, layout in paths if len(path) > 1]
        self.incoming_floating_operands = {operand: layout for path, operand, layout in paths if len(path) == 1}
        self.floating_capture_names = frozenset(path[0][1] for path, _, _ in paths)
        self.shared_loop_scope = node.attr('body')
        try:
            return super().lower_loop(node)
        finally:
            self.shared_loop_scope = previous
            self.incoming_floating_paths, self.incoming_floating_operands, self.floating_capture_names = incoming

    def lower_packing_memory(self, node):
        selected = self.shared_reads.get((self.shared_loop_scope, Kernel('shared_read', node).digest)) \
            if node.op == 'memory_read' else None
        if (node.op == 'memory_read' and node.dtype.value == 'f32'
                and (selected is None or selected.value.dtype.value == 'f32')):
            from .grid_shared_float import lower_read
            result = lower_read(self, node)
            return super().lower_packing_memory(node) if result is None else result
        demand = self.read_layouts.get(node)
        if selected is None or demand is None:
            return super().lower_packing_memory(node)
        if demand.captures and any(policy.vectorize is False for policy in self.region_policies.values()):
            raise ValueError('shared packed captures require vectorized regions')
        if selected.layout.axis != demand.axis or selected.value.shape != demand.value.shape:
            raise ValueError('shared operand orientation differs from its preparation')
        child, _, _ = self.packed_child(demand.matrix)
        size = (child.a_bytes, child.b_bytes)[demand.axis]
        if size > 4 * math.prod(node.shape):
            raise ValueError('selected read does not use packed storage')
        selected.bytes = size
        selected.packing_schedule = self.product_schedule(demand.matrix)
        slot = self.reserve_workspace(size * self.read_count(selected), pinned=True)
        # Capture scalar expressions while lowering is inside the source loop.
        loop_inputs = {n.attr('name'): n for n in Kernel('read_domain', node).inputs}
        iteration = self.region_values.get(loop_inputs.get('iteration'))
        if selected.iteration and iteration is None:
            raise ValueError('shared iteration has no SSA binding')
        self.shared_slots[slot] = selected, iteration
        result = []
        self.expression(node.args[0], (), result, {})
        self.region_values[node] = self.const(result, 0, 'i32')
        self.shared_cost_sites[self.region_values[node].name] = selected
        for operand in demand.operands:
            self.packed_read_operands[operand] = slot
        self.packed_capture_paths.extend((path, operand, slot) for path, operand in demand.captures)
        return result

    def read_count(self, record):
        axes = (*record.axes, *((-1,) if record.iteration else ()))
        return math.prod(n for a, n in zip(axes, record.grid) if a not in self.domain_axes)

    def workspace_base(self, body, base, unit=1, addend=0):
        value = super().workspace_base(body, base, unit, addend)
        if base not in self.shared_slots:
            return value
        record, iteration = self.shared_slots[base]
        if unit != 1 or addend:
            raise ValueError('unsupported packed-byte address')
        index = self.const(body, 0)
        for axis in record.axes:
            if axis in self.domain_axes:
                continue
            node = next(n for n in self.kernel.inputs if n.attr('name') == f'_aks_grid_id_{axis}')
            coordinate = self.cast(body, self.expression(node, (), body, {}), 'i64')
            index = self.binary(body, 'add', self.binary(body, 'mul', index,
                self.const(body, self._grid[axis])), coordinate)
        if record.iteration:
            index = self.binary(body, 'add', self.binary(body, 'mul', index,
                self.const(body, record.trips)), self.cast(body, iteration, 'i64'))
        return self.binary(body, 'add', value, self.binary(body, 'mul', index, self.const(body, record.bytes)))


def _consumer(kernel, schedule, target, grid, records, *, block_plan=None, automatic=False,
              domain_axes=(), coalesce=False, matrix_streams=True, column_banks=True, mapped_epilogues=True,
              bf16_column_banks=True, bfloat_streams=False, fp32_stream_policy=True, transient_prefix=False,
              resident_products=False, exclusive_storage=False, guarded_bf16_extrema=True, early_fp32_columns=True,
              coalesce_shared_exports=True, elementwise_map_masks=True, transpose_panels=True, wide_bfloat_columns=True):
    lowerer = SharedLowerer(kernel, schedule, target, records, block_plan=block_plan, automatic=automatic)
    lowerer.transpose_panels_enabled = transpose_panels
    lowerer.wide_bfloat_columns = wide_bfloat_columns
    lowerer.elementwise_map_masks = elementwise_map_masks
    lowerer.retain_shared_products = resident_products
    lowerer.streamed_fp32_enabled = matrix_streams
    lowerer.early_fp32_columns = early_fp32_columns
    lowerer.coalesce_shared_exports = coalesce_shared_exports
    lowerer.streamed_bfloat_enabled = bfloat_streams
    lowerer.banked_columns_enabled = column_banks
    lowerer.mapped_epilogues_enabled = mapped_epilogues
    lowerer.bf16_column_banks_enabled = bf16_column_banks
    lowerer.guarded_bf16_extrema = guarded_bf16_extrema
    from .fp32_stream_policy import eligible
    lowerer.fp32_stream_policy = fp32_stream_policy and eligible(
        kernel, target, automatic=automatic, domain_axes=domain_axes)
    lowerer.wide_column_banks_enabled = lowerer.fp32_stream_policy
    lowerer.fp32_map_pipeline_enabled = lowerer.fp32_stream_policy and (
        block_plan is None or block_plan.policy.pipeline != 1)
    lowerer._grid = grid
    lowerer.domain_axes = domain_axes
    program = lowerer.lower()
    from .grid_packing_work import layout_use_work
    layout_work = layout_use_work(program, grid, lowerer.shared_cost_sites, records)
    if len(lowerer.shared_slots) != len(records):
        raise ValueError('not all selected reads lowered into shared operands')
    allocations = {row['base']: row for row in program.workspace_plan['allocations']}
    shared_ranges = []
    for base, (record, _) in lowerer.shared_slots.items():
        row = allocations[base]
        record.base = row['offset']
        shared_ranges.append((row['offset'], row['offset'] + row['size']))
    shared_ranges.sort()
    from .grid_preparation_reuse import relocate as shared_relocate
    shared_map, shared_end = shared_relocate(records, shared_ranges, schedule, target, enabled=coalesce)
    exclusive = False
    if exclusive_storage:
        from .grid_exclusive_storage import compact as compact_exclusive
        shared_map, compact_end = compact_exclusive(kernel, records, shared_ranges, shared_map, shared_end, domain_axes)
        exclusive, shared_end = compact_end < shared_end, compact_end
    private_stride = (program.workspace_bytes - sum(end - begin for begin, end in shared_ranges) + 63) // 64 * 64
    transient = False
    if transient_prefix:
        from .grid_transient_prefix import compact
        shared_map, shared_end, transient = compact(records, shared_map, shared_end, private_stride, domain_axes)
    for record in records:
        record.base = shared_map[record.base]
    def relocate(base):
        if base in shared_map:
            return shared_map[base]
        if any(begin < base < end for begin, end in shared_ranges):
            raise ValueError('private reference overlaps a shared allocation')
        return base - sum(end-begin for begin, end in shared_ranges if end <= base)
    references = {name: (base, unit, addend) for name, base, unit, addend in program.workspace_references}
    roots = {}
    from .workspace import ADDRESS_OPERATIONS
    def provenance(block):
        for ins in block:
            if ins.result is not None and ins.result.name in references:
                roots[ins.result] = {references[ins.result.name][0]}
            provenance(ins.body)
            if ins.result is not None and ins.op in ADDRESS_OPERATIONS:
                roots[ins.result] = set().union(*(roots.get(v, set()) for v in ins.args))
    provenance([*program.setup, *program.body])
    rewritten_loads = set()
    def rewrite(block):
        result = []
        for ins in block:
            reference = references.get(ins.result.name) if ins.result is not None else None
            if reference is not None:
                base, unit, addend = reference
                if ins.op != 'constant' or unit not in (1, 4, 8):
                    raise ValueError('unsupported private workspace relocation')
                changed = replace(ins, attrs={**ins.attrs, 'value': relocate(base)//unit + addend})
                result.append(changed)
            elif ins.op in {'arm_load_bf16', 'arm_load_f16', 'arm_load_i8', 'arm_workspace_load'}:
                source = roots.get(ins.args[1], set())
                shared = source.intersection(shared_map)
                if shared:
                    if len(source) != 1:
                        raise ValueError('ambiguous packed pointer provenance')
                    rewritten_loads.update(shared)
                    if ins.op == 'arm_workspace_load':
                        from .lowering import Instruction, Value
                        truth = Value('shared_f32_true_' + ins.result.name, 'bool')
                        result.append(Instruction('constant', truth, attrs={'value': True}))
                        result.append(replace(ins, op='arm_packed_load', args=(*ins.args, ins.args[1], truth),
                                              attrs={**ins.attrs, 'input': len(kernel.inputs)}))
                    else:
                        result.append(replace(ins, attrs={**ins.attrs, 'input': len(kernel.inputs)}))
                else:
                    result.append(ins)
            elif 'workspace' in ins.attrs:
                base = ins.attrs['workspace']
                if base in shared_map:
                    raise ValueError('unsupported shared indexed access')
                result.append(replace(ins, attrs={**ins.attrs, 'workspace': relocate(base)}, body=rewrite(ins.body)))
            else:
                result.append(replace(ins, body=rewrite(ins.body)))
        return result
    from .internal_inputs import InternalInput
    from .candidate_storage import shared_access_windows
    storage_analysis = shared_access_windows(program, shared_map, shared_end, domain_axes)
    program = replace(program, body=rewrite(program.body), setup=rewrite(program.setup),
                      workspace_bytes=private_stride, workspace_references=(), workspace_plan=None, allocations=(),
                      storage_analysis=storage_analysis,
                      internal_inputs=(InternalInput('_aks_shared_packed', shared_end),))
    if rewritten_loads != shared_map.keys():
        raise ValueError('shared operands did not resolve to typed packed loads')
    return program, shared_end, private_stride, layout_work, transient, exclusive


def producer(record, schedule, target):
    if record.scalar_index is not None:
        from .grid_scalar_prefix import producer as scalar_producer
        return record.scalar_program or scalar_producer(record, target)
    if record.value.dtype.value == 'f32':
        from .grid_shared_float import producer as floating_producer
        return floating_producer(record, schedule, target)
    schedule = replace(schedule, _column_exports=False)
    if record.packing_schedule is not None:
        chosen = record.packing_schedule
        schedule = replace(schedule, tile=chosen.tile, k_pipeline=chosen.k_pipeline,
                           reduction_unroll=chosen.reduction_unroll, load_ahead=chosen.load_ahead)
    graph = Kernel('shared_operand', record.value)
    read = next(n for n in graph.nodes if n.op == 'memory_read')
    value = record.value
    axis = record.layout.axis
    if len(value.shape) != 2:
        raise ValueError('packed producer requires a two-dimensional operand')
    other = input_tensor('_aks_unused_operand', (16, value.shape[0]) if axis == 1 else (value.shape[1], 16), value.dtype)
    matrix = other @ value if axis == 1 else value @ other
    kernel = Kernel('shared_prepare', matrix)
    lowerer = RegionSMELowerer(kernel, schedule, target)
    lowerer.read_layouts = {read: PackedRead(matrix, axis, value, (value,))}
    body = lowerer.lower_packing_memory(read)
    result = lowerer.make_program(body)
    if result.workspace_bytes != record.bytes:
        raise ValueError(f'producer/consumer packed layout differs: {result.workspace_bytes} != {record.bytes}')
    return replace(result, schedule=schedule, sve_bits=target.sve_bits)


