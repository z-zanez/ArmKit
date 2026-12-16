"""Per-submission packing reuse for ordered native DAGs, without execution."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np

from .graph import DependencyPlan, _dependency_plan, _overlap


@dataclass(frozen=True)
class _GraphPreparationUse:
    identity: str
    size: int
    writers: tuple = ()
    buffer: int | None = None
    active: bool = True
    unused: bool = False

    def __post_init__(self):
        if not isinstance(self.identity, str) or not self.identity:
            raise ValueError('preparation identity must be nonempty')
        if type(self.size) is not int or self.size < 0:
            raise ValueError('preparation size must be nonnegative')
        if (not isinstance(self.writers, tuple) or any(type(i) is not int or i < 0 for i in self.writers)
                or tuple(sorted(set(self.writers))) != self.writers):
            raise ValueError('writers must be ordered unique call indices')
        if self.buffer is not None and (type(self.buffer) is not int or self.buffer < 0):
            raise ValueError('preparation buffer must be nonnegative')
        if type(self.active) is not bool:
            raise TypeError('preparation activity must be a Boolean')
        if type(self.unused) is not bool or (self.unused and self.active):
            raise ValueError('unused preparation must be inactive')


@dataclass(frozen=True)
class _GraphPreparationCall:
    workspace_bytes: int
    regions: tuple = ()
    has_checks: bool = False
    allocations: tuple | None = None
    branch_guards: tuple = ()

    def __post_init__(self):
        if type(self.workspace_bytes) is not int or self.workspace_bytes < 0:
            raise ValueError('call workspace must be nonnegative')
        if not isinstance(self.regions, tuple) or any(not isinstance(r, _GraphPreparationUse) for r in self.regions):
            raise ValueError('call regions must be preparation uses')
        if any(r.size > self.workspace_bytes for r in self.regions):
            raise ValueError('preparation exceeds call workspace')
        if type(self.has_checks) is not bool:
            raise TypeError('has_checks must be a Boolean')
        if (not isinstance(self.branch_guards, tuple) or any(not isinstance(g, tuple) or len(g) != 2
                or not isinstance(g[0], str) or type(g[1]) is not bool for g in self.branch_guards)
                or self.branch_guards != tuple(sorted(dict(self.branch_guards).items()))):
            raise ValueError('invalid preparation branch guards')
        if any(r.unused for r in self.regions) and not self.branch_guards:
            raise ValueError('unused preparation requires proven branch guards')
        if self.allocations is not None:
            if (not isinstance(self.allocations, tuple) or any(
                    not isinstance(a, tuple) or len(a) != 3
                    or type(a[0]) is not int or type(a[1]) is not int
                    or a[0] < 0 or a[1] < 0 or a[0] + a[1] > self.workspace_bytes
                    or type(a[2]) is not bool for a in self.allocations)):
                raise ValueError('invalid call allocations')
            for region in self.regions:
                allocation = (region.buffer, region.size, True)
                if region.buffer is None or allocation not in self.allocations:
                    raise ValueError('preparation requires its pinned allocation')
                if region.size and any(size and (base, size, pinned) != allocation
                        and max(base, region.buffer) < min(base + size, region.buffer + region.size)
                        for base, size, pinned in self.allocations):
                    raise ValueError('preparation overlaps private allocation')
            buffers = [r.buffer for r in self.regions if r.size]
            if len(set(buffers)) != len(buffers):
                raise ValueError('duplicate preparation buffers')


@dataclass(frozen=True)
class _SharedGraphPreparation:
    identity: str
    size: int
    epoch: tuple
    source: tuple
    consumers: tuple
    offset: int
    guards: tuple = ()
    ready_after: tuple = ()


@dataclass(frozen=True)
class _GraphPreparationLayout:
    groups: tuple
    private_offsets: tuple
    workspace_bytes: int
    nodes: tuple
    dependencies: DependencyPlan
    private_mappings: tuple = ()
    direct_regions: tuple = ()
    unused_regions: tuple = ()
    branch_guards: tuple = ()
    storage_reuse: bool = False
    storage_compaction: bool = False
    inline_preparations: tuple = ()

    @property
    def saved_preparation_executions(self):
        return sum(len(g.consumers)-1 for g in self.groups)

    @property
    def early_preparation_executions(self):
        return sum(len(g.consumers) == 1 for g in self.groups)

    def to_dict(self):
        bounded = any(g.ready_after for g in self.groups)
        version = (8 if self.storage_compaction else 7 if bounded else 6 if self.early_preparation_executions else 5 if self.storage_reuse else
                   4 if self.unused_regions else 3 if self.direct_regions else
                   2 if self.private_mappings else 1)
        return dict(kind='dag-shared-preparation', version=9 if self.inline_preparations else version, lifetime='one-submission',
            **({'inline_preparations': self.inline_preparations, 'base_version': version}
               if self.inline_preparations else {}),
            workspace_bytes=self.workspace_bytes, private_offsets=self.private_offsets,
            saved_preparation_executions=self.saved_preparation_executions,
            groups=[dict(identity=g.identity, size=g.size, epoch=g.epoch, source=g.source,
                         consumers=g.consumers, offset=g.offset,
                         **({'guards': g.guards} if g.guards else {}),
                         **({'ready_after': g.ready_after} if g.ready_after else {})) for g in self.groups],
            nodes=self.nodes, dependencies=self.dependencies.to_dict(),
            **({'private_mappings': self.private_mappings} if self.private_mappings else {}),
            **({'direct_regions': self.direct_regions} if self.direct_regions else {}),
            **({'unused_regions': self.unused_regions, 'branch_guards': self.branch_guards}
               if self.unused_regions else {}),
            **({'storage_reuse': 'dependency-lifetimes'} if self.storage_reuse else {}),
            **({'storage_compaction': 'interference'} if self.storage_compaction else {}),
            **({'early_preparation_executions': self.early_preparation_executions}
               if self.early_preparation_executions else {}),
            **({'preparation_window': 'one-predecessor'} if bounded else {}))


def _plan_graph_preparations(calls, dependency_plan, *, eliminate_inactive=True, reuse_storage=True,
                             hoist_single=False, bounded_lookahead=False, compact_storage=True):
    """Share exact producers only within the same ordered input-write epoch.

    Added producers wait for writes and preceding checked effects. Sharing is
    restricted to readers with the same check history; this avoids cycles when
    a later check depends on an earlier reader of the same input.
    Every original edge remains between original calls; unrelated predecessor
    branches do not delay packing. Validated allocation extents allow removing
    shared packing holes; legacy facts without extents retain full private scratch.
    The internal single-use candidate requires a predecessor outside the input
    and checked-effect dependency closure, plus exact allocation extents.
    """
    calls = tuple(calls)
    if type(bounded_lookahead) is not bool or (bounded_lookahead and not hoist_single):
        raise ValueError('bounded preparation requires single-use hoisting')
    if any(not isinstance(c, _GraphPreparationCall) for c in calls):
        raise TypeError('expected graph preparation calls')
    if not isinstance(dependency_plan, DependencyPlan) or dependency_plan.count != len(calls):
        raise ValueError('preparation dependency count differs')
    edges = {}
    for edge in dependency_plan.edges:
        if (type(edge.source) is not int or type(edge.target) is not int
                or not 0 <= edge.source < len(calls) or not 0 <= edge.target < len(calls)
                or edge.source == edge.target):
            raise ValueError('invalid preparation dependency edge')
        edges.setdefault((edge.source, edge.target), set()).update(edge.reasons)
    canonical = _dependency_plan(len(calls), edges)
    if canonical != dependency_plan:
        raise ValueError('noncanonical preparation dependency plan')
    order = tuple(i for stage in canonical.stages for i in stage)
    rank = {call: index for index, call in enumerate(order)}
    ancestors = [set() for _ in calls]
    parents = [[] for _ in calls]
    for source, target in edges:
        parents[target].append(source)
    for call in order:
        for source in parents[call]:
            ancestors[call].update((source, *ancestors[source]))
    uses = {}
    checks = {i for i, call in enumerate(calls) if call.has_checks}
    for index, call in enumerate(calls):
        for region_index, region in enumerate(call.regions):
            if any(w >= len(calls) for w in region.writers):
                raise ValueError('preparation writer outside graph')
            # The supplied graph must already order all conflicting reads/writes.
            if any((w not in ancestors[index] if w < index else index not in ancestors[w])
                   for w in region.writers if w != index):
                raise ValueError('preparation writer is not ordered with its reader')
            if not region.size or not region.active or call.has_checks:
                continue
            epoch = tuple(w for w in region.writers if w < index)
            guards = tuple(sorted(ancestors[index] & checks))
            uses.setdefault((region.identity, region.size, epoch, guards), []).append((index, region_index))
    align = lambda value: (value+63)//64*64
    groups, cursor = [], 0
    def frontier(nodes):
        covered = set().union(*(ancestors[i] for i in nodes)) if nodes else set()
        return nodes - covered

    for (identity, size, epoch, guards), readers in uses.items():
        ready_after = ()
        if len(readers) < 2:
            reader, _ = readers[0]
            ready = set(epoch) | set(guards)
            for prerequisite in (*epoch, *guards):
                ready.update(ancestors[prerequisite])
            if (not hoist_single or calls[reader].allocations is None
                    or not ancestors[reader] - ready):
                continue
            if bounded_lookahead:
                # Leave the immediate predecessor frontier available for overlap.
                # Older calls gate packing, so storage can be reused along chains.
                older = ancestors[reader] - frontier(ancestors[reader])
                ready_after = tuple(sorted(frontier(older) - ready))
        readers = tuple(readers)
        source = min(readers, key=lambda value: (rank[value[0]], value[1]))
        groups.append(_SharedGraphPreparation(identity, size, epoch, source, readers, cursor, guards, ready_after))
        cursor += align(size)
    selected = {call for group in groups for call, _ in group.consumers}
    private, mappings, direct, unused, guards, private_sizes = [], [], [], [], [], []
    shared = {(call, region): group for group in groups for call, region in group.consumers}
    for index, call in enumerate(calls):
        inactive = tuple(i for i, r in enumerate(call.regions) if not r.active and not r.unused and r.size
                         and index in selected and call.allocations is not None and eliminate_inactive)
        dead = tuple(i for i, r in enumerate(call.regions) if r.unused and r.size
                     and index in selected and call.allocations is not None)
        direct.append(inactive)
        unused.append(dead)
        guards.append(call.branch_guards if dead else ())
        private.append(cursor if index in selected else None)
        if index not in selected or call.allocations is None:
            mappings.append(None)
            if index in selected:
                cursor += align(call.workspace_bytes)
        else:
            from .preparation import _compact_private_allocations
            removed = {r.buffer for i, r in enumerate(call.regions) if (index, i) in shared or i in inactive or i in dead}
            mapping, cursor = _compact_private_allocations(
                [a for a in call.allocations if a[0] not in removed], cursor)
            for i, region in enumerate(call.regions):
                if (index, i) in shared:
                    mapping[region.buffer] = shared[index, i].offset
            for base, size, _ in call.allocations:
                if not size:
                    mapping.setdefault(base, 0)
            mappings.append(tuple(sorted(mapping.items())))
        private_sizes.append(cursor - private[-1] if private[-1] is not None else 0)
    nodes, owned = [], [[] for _ in calls]
    for index, group in enumerate(groups):
        owned[group.source[0]].append(index)
    for call in order:
        nodes.extend(('prepare', g) for g in owned[call])
        nodes.append(('call', call))
    node_ids = {node: index for index, node in enumerate(nodes)}
    transformed = {}

    def edge(source, target, reason):
        transformed.setdefault((node_ids[source], node_ids[target]), set()).add(reason)

    for pair, reasons in edges.items():
        for reason in reasons:
            edge(('call', pair[0]), ('call', pair[1]), reason)
    for index, group in enumerate(groups):
        producer = ('prepare', index)
        for parent in group.epoch:
            edge(('call', parent), producer, 'producer-after-prerequisite')
        for parent in group.guards:
            edge(('call', parent), producer, 'producer-after-effect')
        for parent in group.ready_after:
            edge(('call', parent), producer, 'producer-window')
        for reader, _ in group.consumers:
            edge(producer, ('call', reader), 'prepared-operand')
    plan = _dependency_plan(len(nodes), transformed)
    compact = tuple(mappings) if any(m is not None for m in mappings) else ()
    layout = _GraphPreparationLayout(tuple(groups), tuple(private), cursor, tuple(nodes), plan, compact,
        tuple(direct) if any(direct) else (), tuple(unused) if any(unused) else (),
        tuple(guards) if any(unused) else ())
    if reuse_storage:
        from .graph_storage import reuse_graph_storage
        layout = reuse_graph_storage(layout, calls, private_sizes, compact_storage=compact_storage)
    return layout


def _operand_identity(region, program, inputs, views, *, signature=None, storage=None,
                      canonical_views=True, canonical_expressions=True):
    from .ir import Kernel
    from .partition import _input_view
    if canonical_views and _input_view(region.operand):
        from .ir import input_tensor
        from .preparation_views import operand_view
        key = operand_view(region.operand, program, inputs, storage=storage)
        if key not in views:
            views[key] = len(views)
        operand = input_tensor('operand_0', region.operand.shape, region.operand.dtype)
        data = Kernel('operand', operand).to_dict(include_sources=False)
        text = json.dumps(dict(operand=data, bindings=[views[key]], layout=dict(region.layout),
                               size=region.size), sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(text.encode()).hexdigest()
    if canonical_views and canonical_expressions and not _input_view(region.operand):
        from .bound_expression import bind_expression
        schedule = getattr(program, 'schedule', None)
        if schedule is not None and schedule.math_mode == 'strict':
            bound = bind_expression(region.operand, program, inputs, storage=storage)
            if bound is not None:
                bindings = []
                for key in bound.views:
                    if key not in views:
                        views[key] = len(views)
                    bindings.append(views[key])
                text = json.dumps(dict(operand=bound.kernel.to_dict(include_sources=False),
                    bindings=bindings, layout=dict(region.layout), size=region.size,
                    semantics=dict(math_mode=schedule.math_mode, bf16_mode=schedule.bf16_mode)),
                    sort_keys=True, separators=(',', ':'))
                return hashlib.sha256(text.encode()).hexdigest()
    graph = Kernel('operand', region.operand)
    data = graph.to_dict(include_sources=False)
    bindings = []
    names = {node.attr('name'): 'operand_'+str(index) for index, node in enumerate(graph.inputs)}
    for node in graph.inputs:
        position = program.kernel.inputs.index(node)
        array = inputs[position]
        key = ((array.ctypes.data, array.dtype.str, array.shape, array.strides) if signature is None
               else signature(array, node))
        if key not in views:
            views[key] = len(views)
        bindings.append(views[key])
    for record in data['nodes']:
        if record['op'] == 'input':
            record['attrs']['name'] = names[record['attrs']['name']]
    text = json.dumps(dict(operand=data, bindings=bindings, layout=dict(region.layout), size=region.size),
                      sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


def _preparation_active(region, program, inputs):
    """Do not launch shared work when the existing view guard skips packing.

    Preserve region indices. Selected stages can remove inactive private packs;
    ordinary kernels retain their live direct/packed guards for fresh bindings.
    Unknown formats keep their original conservative sharing behavior.
    """
    from .composition_layout import _source_axis
    layout = dict(region.layout)
    axis = layout.get('axis', -1)
    if layout.get('kind') != 'vector-view' or layout.get('conditional') is not True or axis < 0:
        return True
    source = _source_axis(region.operand, axis)
    if source is None:
        return True
    name, source_axis, step = source
    array = next(array for node, array in zip(program.kernel.inputs, inputs) if node.attr('name') == name)
    return array.strides[source_axis] * step != array.itemsize


@dataclass(frozen=True)
class _PreparationBinding:
    kernel: object
    metadata: dict
    inputs: tuple
    writes: tuple
    workspace_bytes: int


def _inspect_preparation_bindings(calls, dependency_plan, compiler, target, *,
                                  overlap=_overlap, signature=None, prune_inactive=True,
                                  eliminate_inactive=True, prune_unused=True, reuse_storage=True,
                                  hoist_single=False, bounded_lookahead=False, storage=None,
                                  canonical_views=True, canonical_expressions=True, compact_storage=True):
    """Inspect buffer metadata only; callers own locking and real/virtual views."""
    from .compilation_reuse import arm_program
    from .ir import Kernel
    from .preparation import validate_preparations
    from .schedule import Schedule
    from .preparation_demand import unused_preparations
    programs, facts, views, lowered = {}, [], {}, {}
    for index, call in enumerate(calls):
        metadata = call.metadata
        schedule = metadata.get('schedule', {})
        regions, guards = [], ()
        if (schedule.get('matrix_engine') in ('sme', 'sve') and schedule.get('threads', 1) == 1
                and 'preparation_stage' not in metadata):
            setting = Schedule(**schedule)
            backend = metadata['backend']
            # Include source locations so equal semantics cannot conflate diagnostics.
            from .resources import compilation_resources, resources_from_metadata
            resources = resources_from_metadata(metadata)
            key = call.kernel.to_json(), backend, setting, metadata.get('source_sha256'), resources
            if key not in lowered:
                with compilation_resources(resources):
                    _, _, current = compiler._source(call.kernel, backend, setting, target)
                    program = arm_program(compiler, call.kernel, backend, setting, target)
                if current['source_sha256'] != metadata.get('source_sha256'):
                    from .scale_words import has_short_scale, historical_packing
                    if setting.matrix_engine == 'sme' and has_short_scale(call.kernel):
                        from .compilation_reuse import arm_emitter
                        with historical_packing(), compilation_resources(resources):
                            historical = arm_program(compiler, call.kernel, backend, setting, target)
                            source = arm_emitter(backend, 'sme').emit(historical)
                            previous = compiler._source_metadata(historical, backend, target, source, kernel=call.kernel)
                        if previous['source_sha256'] == metadata.get('source_sha256'):
                            current, program = previous, historical
                if current['source_sha256'] != metadata.get('source_sha256'):
                    from .sve_root_math import legacy_program
                    from .arm_codegen import VectorCEmitter, VectorLLVMEmitter
                    historical = legacy_program(call.kernel, setting, target)
                    if historical is not None:
                        emitter = VectorLLVMEmitter() if backend == 'llvm' else VectorCEmitter()
                        source = emitter.emit(historical)
                        previous = compiler._source_metadata(historical, backend, target, source, kernel=call.kernel)
                        if previous['source_sha256'] == metadata.get('source_sha256'):
                            current, program = previous, historical
                if current['source_sha256'] != metadata.get('source_sha256'):
                    from .sve_matvec_k import legacy_program
                    from .arm_codegen import VectorCEmitter, VectorLLVMEmitter
                    historical = legacy_program(call.kernel, setting, target)
                    if historical is not None:
                        emitter = VectorLLVMEmitter() if backend == 'llvm' else VectorCEmitter()
                        source = emitter.emit(historical)
                        previous = compiler._source_metadata(historical, backend, target, source, kernel=call.kernel)
                        if previous['source_sha256'] == metadata.get('source_sha256'):
                            current, program = previous, historical
                if current['source_sha256'] != metadata.get('source_sha256'):
                    from .layout_traversal import legacy_program
                    from .arm_codegen import VectorCEmitter, VectorLLVMEmitter
                    historical = legacy_program(call.kernel, setting, target)
                    if historical is not None:
                        emitter = VectorLLVMEmitter() if backend == 'llvm' else VectorCEmitter()
                        source = emitter.emit(historical)
                        previous = compiler._source_metadata(historical, backend, target, source, kernel=call.kernel)
                        if previous['source_sha256'] == metadata.get('source_sha256'):
                            current, program = previous, historical
                if current['source_sha256'] != metadata.get('source_sha256'):
                    from .sme_fp32_grid import legacy_grid_program
                    from .arm_codegen import ArmCEmitter, ArmLLVMEmitter
                    with compilation_resources(resources):
                        historical = legacy_grid_program(call.kernel, setting, target)
                        if historical is not None and metadata.get('block_plan') is not None:
                            from .arm_pipeline import plan_arm_request, describe_block_program
                            _, block, automatic = plan_arm_request(call.kernel, setting, target)
                            historical = describe_block_program(historical, setting, block, automatic)
                    if historical is not None:
                        emitter = ArmLLVMEmitter() if backend == 'llvm' else ArmCEmitter()
                        source = emitter.emit(historical)
                        previous = compiler._source_metadata(historical, backend, target, source, kernel=call.kernel)
                        if previous['source_sha256'] == metadata.get('source_sha256'):
                            current, program = previous, historical
                if program.preparations:
                    validate_preparations(program)
                lowered[key] = current, program
            current, program = lowered[key]
            if current['source_sha256'] != metadata.get('source_sha256'):
                raise ValueError('graph kernel differs from current compiler')
            if tuple(n.attr('name') for n in program.kernel.inputs) != tuple(
                    n.attr('name') for n in call.kernel.inputs):
                raise ValueError('lowering changed graph input ABI')
            programs[index] = (program, backend)
            dead, guards = unused_preparations(program, call.inputs, call.writes) if prune_unused else ((), ())
            for region_index, region in enumerate(program.preparations):
                operand_inputs = Kernel('operand', region.operand).inputs
                sources = tuple(a for a, n in zip(call.inputs, program.kernel.inputs) if n in operand_inputs)
                writers = tuple(i for i, other in enumerate(calls)
                                if any(overlap(a, b) for a in sources for b in other.writes))
                regions.append(_GraphPreparationUse(
                    _operand_identity(region, program, call.inputs, views, signature=signature,
                                      storage=storage, canonical_views=canonical_views,
                                      canonical_expressions=canonical_expressions),
                    region.size, writers, region.buffer,
                    region_index not in dead and (not prune_inactive or _preparation_active(region, program, call.inputs)),
                    region_index in dead))
        has_checks = any(node.op == 'assertion' for node in call.kernel.semantic_nodes)
        allocations = tuple(programs[index][0].allocations) if index in programs else None
        # A bound stride guard can omit an inactive packed buffer. Planning
        # relocates the logical program into new storage, not that smaller view.
        capacity = max(call.workspace_bytes, programs[index][0].workspace_bytes) if index in programs else call.workspace_bytes
        facts.append(_GraphPreparationCall(capacity, tuple(regions), has_checks, allocations, guards))
    return _plan_graph_preparations(facts, dependency_plan, eliminate_inactive=eliminate_inactive,
        reuse_storage=reuse_storage, hoist_single=hoist_single, bounded_lookahead=bounded_lookahead,
        compact_storage=compact_storage), programs


def _inspect_graph_preparations(graph, *, compiler=None, hoist_single=False, bounded_lookahead=False):
    """Return checked programs and address-free placement facts; do not compile."""
    from .pool import PreparedGraph, PreparedReadyGraph
    from .runtime import PreparedCall
    if type(graph) not in (PreparedGraph, PreparedReadyGraph):
        raise TypeError('packing inspection requires an ordinary prepared graph')
    compiler = compiler or graph.pool.compiler
    if compiler is None:
        raise ValueError('packing inspection requires a compiler')
    with graph.pool._borrow(), graph._claim_all():
        graph._validate_metadata()
        bindings = tuple(_PreparationBinding(call.executable.kernel,
            call.executable.metadata.get('metadata', {}) if type(call) is PreparedCall else {},
            call.inputs, getattr(call, 'writes', call.outputs), call.workspace.nbytes)
            for call in graph.original_calls)
        return _inspect_preparation_bindings(bindings, graph.dependency_plan, compiler, graph.pool.target,
            hoist_single=hoist_single, bounded_lookahead=bounded_lookahead)


@dataclass(frozen=True)
class GraphPreparationPlan:
    _graph: object
    _compiler: object
    _layout: _GraphPreparationLayout
    _programs: dict

    @property
    def workspace_bytes(self):
        return self._layout.workspace_bytes

    @property
    def saved_preparation_executions(self):
        return self._layout.saved_preparation_executions

    def to_dict(self):
        return self._layout.to_dict()

    def prepare(self, *, workspace=None, workspace_limit=None, buffer_checks='python', dispatch='ctypes'):
        """Build a ready DAG; packed contents are regenerated on every submission."""
        from .runtime import PreparedCall
        from .shared_launch import _StageBinary
        if workspace_limit is not None and (type(workspace_limit) is not int or workspace_limit < 0):
            raise ValueError('preparation workspace_limit must be nonnegative')
        if workspace_limit is not None and self.workspace_bytes > workspace_limit:
            raise ValueError('preparation workspace exceeds workspace_limit')
        if buffer_checks not in ('python', 'native') or dispatch not in ('ctypes', 'native'):
            raise ValueError('invalid preparation validation or dispatch mode')
        original, layout, pool = self._graph, self._layout, self._graph.pool
        with pool._borrow(), original._claim_all():
            original._validate_metadata()
            if workspace is None:
                workspace = np.empty((self.workspace_bytes+7)//8, 'u8').view('u1')
            if (type(workspace) is not np.ndarray or workspace.dtype != np.dtype('u1')
                    or not workspace.flags.c_contiguous or not workspace.flags.writeable
                    or workspace.ctypes.data % 8 or workspace.nbytes < self.workspace_bytes):
                raise ValueError('preparation workspace requires aligned writable contiguous uint8 storage')
            if any(_overlap(workspace, array) for array in original._buffers):
                raise ValueError('preparation workspace overlaps graph tensors or scratch')
            storage = workspace.reshape(-1)
            calls = original.original_calls
            stages = {('call', i): call for i, call in enumerate(calls)}
            for node, spec, source, metadata in _graph_stage_sources(
                    layout, self._programs, pool.target, self._compiler):
                library, saved = self._compiler._build_artifact(source, metadata['backend'], metadata)
                binary = _StageBinary(spec, library, saved)
                binary._check_target(pool.target)
                stages[node] = PreparedCall(binary, calls[spec.task].inputs, calls[spec.task].outputs, storage)
        return _bind_preparation_graph(original, layout, stages, workspace,
                                       buffer_checks=buffer_checks, dispatch=dispatch)


def _graph_stage_sources(layout, programs, target, compiler):
    """Reconstruct internal stage code for live builds and compiler-free bundles."""
    from .ir import Kernel
    from .preparation import SharedPreparationPlan
    from .preparation_lowering import PreparationStage, _relocate, _select
    from .shared_launch import stage_sources
    shared = {(call, region): group for group in layout.groups for call, region in group.consumers}
    sources = {group.source: i for i, group in enumerate(layout.groups)}
    for index, offset in enumerate(layout.private_offsets):
        if offset is None:
            continue
        program, backend = programs[index]
        original_program = program
        ordinals = tuple(range(len(program.preparations)))
        if layout.unused_regions:
            from .preparation_demand import specialize_unused_preparations
            program, ordinals = specialize_unused_preparations(program, layout.unused_regions[index],
                                                              layout.branch_guards[index])
        if layout.direct_regions:
            from .preparation_direct import specialize_direct_preparations
            indices = tuple(i for i, ordinal in enumerate(ordinals) if ordinal in layout.direct_regions[index])
            program, retained = specialize_direct_preparations(program, indices)
            ordinals = tuple(ordinals[i] for i in retained)
        compact = layout.private_mappings[index] if layout.private_mappings else None
        mapping = (dict(compact) if compact is not None else
                   {base: offset+base for base, _, _ in program.allocations})
        for region_index, region in zip(ordinals, program.preparations):
            if (index, region_index) in shared:
                mapping[region.buffer] = shared[index, region_index].offset
        relocated = _relocate(program, mapping, layout.workspace_bytes)
        retained, local = set(), []
        for region_index, region in zip(ordinals, relocated.preparations):
            key = (index, region_index)
            if key not in shared:
                retained.update(range(region.start, region.stop))
            elif key in sources:
                if sources[key] in layout.inline_preparations:
                    retained.update(range(region.start, region.stop))
                else:
                    local.append((('prepare', sources[key]), PreparationStage('prepare', index, region_index,
                        _select(relocated, [], relocated.setup[region.start:region.stop]))))
        local.append((('call', index), PreparationStage('compute', index, None,
            _select(relocated, [ins for i, ins in enumerate(relocated.setup) if i in retained], relocated.body))))
        identity = SharedPreparationPlan(json.dumps(dict(kind='dag-preparation-stages',
            layout=layout.to_dict(), kernel=program.kernel.digest, schedule=program.schedule.to_dict(),
            target=target.to_dict()), sort_keys=True))
        for (node, spec), (source, _, metadata) in zip(local,
                stage_sources(compiler, [spec for _, spec in local], identity, backend)):
            if spec.role == 'prepare':
                operands = Kernel('operand', original_program.preparations[spec.region].operand).inputs
                metadata['preparation_inputs'] = [i for i, n in enumerate(program.kernel.inputs) if n in operands]
            yield node, spec, source, metadata


def _bind_preparation_graph(original, layout, stages, workspace, *, buffer_checks, dispatch):
    from .pool import PreparedReadyGraph
    result = PreparedReadyGraph.__new__(PreparedReadyGraph)
    result._original_calls = tuple(stages[node] for node in layout.nodes)
    result._dependency_plan = layout.dependencies
    result._initialize_graph(original.pool, buffer_checks=buffer_checks, dispatch=dispatch)
    result._claim_locks = tuple({id(lock): lock for lock in (*result._claim_locks, *original._claim_locks)}.values())
    result._retain_buffer_metadata((*original._buffers, workspace))
    result._outputs = original.outputs
    if layout.groups:
        result.preparation_plan, result.preparation_workspace = layout.to_dict(), workspace
        result._original_preparation_graph = original
    return result


def inspect_graph_preparations(graph, *, compiler=None, write_scope='submission'):
    if write_scope != 'submission':
        raise ValueError('DAG preparation lifetime must be one submission')
    compiler = compiler or graph.pool.compiler
    layout, programs = _inspect_graph_preparations(graph, compiler=compiler)
    return GraphPreparationPlan(graph, compiler, layout, programs)
