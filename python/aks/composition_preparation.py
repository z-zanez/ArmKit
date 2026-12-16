"""Allocation-free DAG packing preflight using actual composition storage wiring."""

from dataclasses import dataclass, field, replace

import numpy as np

from .access import bound_accesses
from .composition import CompositionPlan, _composition_bindings
from .graph import _overlap, _plan_accesses
from .graph_preparation import (_GraphPreparationCall, _GraphPreparationUse,
                                _operand_identity, _plan_graph_preparations, _preparation_active,
                                GraphPreparationPlan)
from .ir import Kernel
from .output_layout import validate_output_view
from .preparation import validate_preparations
from .preparation_demand import unused_preparations
from .tensor_metadata import _TensorView


@dataclass(frozen=True)
class _Call:
    inputs: tuple
    outputs: tuple
    workspace: _TensorView
    reads: tuple
    writes: tuple


def _metadata_overlap(left, right):
    if type(left) is not _TensorView and type(right) is not _TensorView:
        return _overlap(left, right)
    if type(left) is not _TensorView or type(right) is not _TensorView:
        return False
    if left.storage != right.storage or not left.size or not right.size:
        return False
    low, high = left.bounds()
    start, stop = right.bounds()
    return low < stop and start < high


def _signature(array, node):
    if type(array) is not _TensorView:
        return array.ctypes.data, array.dtype.str, array.shape, array.strides
    return (array.storage, array.offset), np.dtype(node.dtype.numpy_name).str, array.shape, array.strides


@dataclass(frozen=True)
class _CompositionPreparation:
    original_workspace_bytes: int
    layout: object
    retained_workspace_bytes: int
    programs: tuple = field(default=(), repr=False, compare=False)
    calls: tuple = field(default=(), repr=False, compare=False)
    bindings: tuple = field(default=(), repr=False, compare=False)

    @property
    def packing_offset(self): return (self.retained_workspace_bytes+63)//64*64

    @property
    def workspace_bytes(self):
        return max(self.original_workspace_bytes, self.packing_offset+self.layout.workspace_bytes)

    @property
    def saved_preparation_executions(self): return self.layout.saved_preparation_executions

    def to_dict(self):
        return dict(kind='composition-preparation', version=2,
                    original_workspace_bytes=self.original_workspace_bytes,
                    retained_workspace_bytes=self.retained_workspace_bytes,
                    packing_offset=self.packing_offset, workspace_bytes=self.workspace_bytes,
                    layout=self.layout.to_dict())

    def verify(self, bound):
        if type(bound) is not GraphPreparationPlan or bound._layout != self.layout:
            raise ValueError('bound DAG preparation differs from metadata preflight')


def _inspect_composition_preparations(plan, inputs, *, outputs=None, hoist_single=False, compiler=None,
                                      bounded_lookahead=False):
    """Describe retained and extra storage without compiling or allocating tensors.

    Inputs are real views, so their aliases are exact. Internal storage follows
    the runtime's reused offsets; public outputs are either actual views or
    fresh disjoint storage. Runtime preparation must still validate the actual
    workspace's disjointness from inputs and outputs before execution.
    """
    if type(plan) is not CompositionPlan:
        raise TypeError('preparation preflight requires CompositionPlan')
    programs = _lower_composition_programs(plan, compiler=compiler)
    return _inspect_composition_bindings(plan, inputs, outputs, programs, hoist_single=hoist_single,
                                         bounded_lookahead=bounded_lookahead)


def _lower_composition_programs(plan, *, compiler=None):
    from .compilation_reuse import arm_program
    programs = {}
    for index, (stage, estimate) in enumerate(zip(plan.stages, plan.estimate.members)):
        if stage.schedule.threads != 1:
            continue
        if compiler is None:
            from .arm_pipeline import planned_arm_program
            program = planned_arm_program(stage.kernel, plan.backend, stage.schedule, plan.target)
        else:
            program = arm_program(compiler, stage.kernel, plan.backend, stage.schedule, plan.target)
        if program.workspace_bytes != estimate.workspace_bytes:
            raise ValueError('preflight workspace differs from inspected stage')
        if tuple((n.attr('name'), n.shape, n.dtype) for n in program.kernel.inputs) != tuple(
                (n.attr('name'), n.shape, n.dtype) for n in stage.kernel.inputs):
            raise ValueError('preflight changed composition stage input ABI')
        if program.preparations:
            validate_preparations(program)
        programs[index] = program
    return programs


def _inspect_composition_bindings(plan, inputs, outputs, programs, *, hoist_single=False, bounded_lookahead=False):
    """Recheck dynamic aliases using the immutable plan's already lowered IR."""
    plan.kernel.input_bindings(inputs)
    roots = {}
    if outputs is None:
        for i in plan.output_ids:
            node = plan.kernel.nodes[i]
            roots[i] = _TensorView.contiguous('output-'+str(i), node.shape, np.dtype(node.dtype.numpy_name).itemsize)
    else:
        outputs = tuple(outputs)
        if len(outputs) != len(plan.output_ids):
            raise ValueError('composition preflight output count differs')
        from .runtime import permits_inplace
        for i, array in zip(plan.output_ids, outputs):
            node = plan.kernel.nodes[i]
            if (type(array) is not np.ndarray or array.shape != node.shape
                    or array.dtype != np.dtype(node.dtype.numpy_name)):
                raise ValueError('composition preflight output type or shape differs')
            validate_output_view(array)
            if i in roots and roots[i] is not array:
                raise ValueError('repeated expression outputs require the same output array')
            if any(_overlap(array, other) for j, other in roots.items() if j != i):
                raise ValueError('composition outputs must not overlap')
            if (len(plan.stages) > 1 or not permits_inplace(plan.kernel)) and any(
                    _overlap(array, other) for other in inputs.values()):
                raise ValueError('composition outputs must not overlap inputs')
            roots[i] = array
    return _inspect_composition_storage(plan, inputs, roots, programs,
        hoist_single=hoist_single, bounded_lookahead=bounded_lookahead)


def _inspect_composition_storage(plan, inputs, roots, programs, *, hoist_single=False, bounded_lookahead=False):
    """Analyze validated real bindings or compiler-owned metadata-only views."""
    offsets, intermediate_bytes = plan.intermediate_layout
    intermediates = {i: plan.intermediate_view(i, offset)
        for i, offset in zip(plan.intermediate_ids, offsets)}
    arrays, destinations = _composition_bindings(plan, inputs, roots, intermediates)
    calls = []
    scratch_offsets, _ = plan.scratch_layout
    for stage, values, out, estimate, offset in zip(
            plan.stages, arrays, destinations, plan.estimate.members, scratch_offsets):
        operands = tuple(values[n.attr('name')] for n in stage.kernel.inputs)
        reads, writes = bound_accesses(stage.kernel, operands, out)
        calls.append(_Call(operands, out,
            _TensorView.contiguous('workspace', (estimate.workspace_bytes,), 1, intermediate_bytes+offset), reads, writes))
    dependencies = _plan_accesses(calls, dependencies=plan.dependencies, overlap=_metadata_overlap)
    facts, views = [], {}
    for index, call in enumerate(calls):
        regions = []
        program = programs.get(index)
        dead, guards = ((), ()) if program is None else unused_preparations(program, call.inputs, call.outputs)
        for region_index, region in enumerate(() if program is None else program.preparations):
            operands = Kernel('operand', region.operand).inputs
            sources = tuple(a for a, n in zip(call.inputs, program.kernel.inputs) if n in operands)
            writers = tuple(i for i, other in enumerate(calls)
                            if any(_metadata_overlap(a, b) for a in sources for b in other.writes))
            regions.append(_GraphPreparationUse(
                _operand_identity(region, program, call.inputs, views, signature=_signature),
                region.size, writers, region.buffer,
                region_index not in dead and _preparation_active(region, program, call.inputs), region_index in dead))
        has_checks = any(node.op == 'assertion' for node in plan.stages[index].kernel.semantic_nodes)
        allocations = None if program is None else tuple(program.allocations)
        facts.append(_GraphPreparationCall(call.workspace.size, tuple(regions), has_checks, allocations, guards))
    layout = _plan_graph_preparations(facts, dependencies, hoist_single=hoist_single,
                                       bounded_lookahead=bounded_lookahead)
    # Selected calls use relocated scratch exclusively. Keep intermediates and
    # every unselected call's scratch below the shared region, even on branches.
    retained = max((intermediate_bytes+offset+estimate.workspace_bytes
                    for index, (estimate, offset) in enumerate(zip(
                        plan.estimate.members, scratch_offsets))
                    if layout.private_offsets[index] is None and estimate.workspace_bytes),
                   default=intermediate_bytes)
    from .scheduled_reads import ReadDescriptor
    descriptors = tuple((tuple(ReadDescriptor.of(a) for a in call.inputs),
                         tuple(ReadDescriptor.of(a) for a in call.outputs)) for call in calls)
    return _CompositionPreparation(plan.workspace_bytes, layout, retained,
                                   tuple((i, (program, plan.backend)) for i, program in programs.items()),
                                   tuple(facts), descriptors)


def _preparation_sources(preflight, plan, compiler):
    from .graph_preparation import _graph_stage_sources
    return tuple(_graph_stage_sources(preflight.layout, dict(preflight.programs), plan.target, compiler))


def _preparation_estimate(preflight, plan, compiler):
    from .runtime import CompilationEstimate
    original = plan.compilation_estimate
    sources = _preparation_sources(preflight, plan, compiler)
    hashes = tuple(sorted(set(original.source_hashes) | {m['source_sha256'] for _, _, _, m in sources}))
    return CompilationEstimate(preflight.workspace_bytes,
        original.source_bytes + sum(len(source.encode()) for _, _, source, _ in sources),
        original.task_count + len(sources), len(hashes), hashes)


@dataclass(frozen=True)
class _CompiledPreparation:
    plan: CompositionPlan
    preflight: _CompositionPreparation
    stages: tuple

    @property
    def workspace_bytes(self): return self.preflight.workspace_bytes

    def bind(self, plan, inputs, outputs, original, workspace, *, buffer_checks, dispatch):
        from .graph_preparation import _bind_preparation_graph
        from .runtime import PreparedCall
        # A compiled function accepts fresh storage. Different aliases may invalidate
        # sharing, but never require compilation or larger scratch at bind time.
        if plan is not self.plan:
            raise ValueError('compiled preparation belongs to a different composition plan')
        programs = {i: program for i, (program, _) in self.preflight.programs}
        current = _inspect_composition_bindings(plan, inputs, outputs, programs,
            hoist_single=bool(self.preflight.layout.early_preparation_executions),
            bounded_lookahead=any(g.ready_after for g in self.preflight.layout.groups))
        if current.layout != self.preflight.layout:
            return original
        start = self.preflight.packing_offset
        storage = workspace.reshape(-1)[start:start+self.preflight.layout.workspace_bytes]
        with original.pool._borrow(), original._claim_all():
            original._validate_metadata()
            calls = original.original_calls
            stages = {('call', i): call for i, call in enumerate(calls)}
            for node, task, binary in self.stages:
                binary._check_target(original.pool.target)
                stages[node] = PreparedCall(binary, calls[task].inputs, calls[task].outputs, storage)
        return _bind_preparation_graph(original, current.layout, stages, storage,
                                       buffer_checks=buffer_checks, dispatch=dispatch)


def _build_prepared_composition(plan, compiler, pool, inputs, outputs=None, *, bounded_lookahead=False):
    from .shared_launch import _StageBinary
    preflight = _inspect_composition_preparations(plan, inputs, outputs=outputs, hoist_single=True,
                                                compiler=compiler, bounded_lookahead=bounded_lookahead)
    if not preflight.layout.groups:
        raise NotImplementedError('composition has no reusable or early operand preparations')
    sources = _preparation_sources(preflight, plan, compiler)
    original = plan.build(compiler, pool=pool)
    stages = []
    for node, spec, source, metadata in sources:
        library, saved = compiler._build_artifact(source, metadata['backend'], metadata)
        binary = _StageBinary(spec, library, saved)
        binary._check_target(pool.target)
        stages.append((node, spec.task, binary))
    return replace(original, _preparation=_CompiledPreparation(plan, preflight, tuple(stages)))
