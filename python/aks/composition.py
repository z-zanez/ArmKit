"""Partition expressions into legal SME/SVE kernels on the native graph runtime."""

from dataclasses import dataclass, field, replace
import math

import numpy as np

from .group import KernelGroup
from .ir import Kernel, input_tensor
from .schedule import Schedule
from .transforms import common_subexpressions


_MATRICES = {'matmul', 'batched_matmul', 'block_scaled_matmul'}
_VIEWS = {'transpose', 'index'}


def _matrix_input_view(operand, materialized, layout_boundaries):
    """Express unit-axis reshapes and unpadded one-tap windows as input strides."""
    chain = []
    value = operand
    widening = None
    while value.op in {'reshape', 'window', 'transpose', 'index', 'cast'}:
        if value in materialized or value in layout_boundaries:
            return None
        if value.op == 'cast':
            if (widening is not None or value.dtype.value != 'f32'
                    or value.args[0].dtype.value not in {'i8', 'u8', 'f16', 'bf16'}):
                return None
            widening = value
        else:
            chain.append(value)
        value = value.args[0]
    if value.op != 'input' or not any(n.op in {'reshape', 'window'} for n in chain):
        return None
    for node in reversed(chain):
        if node.op in _VIEWS:
            value = replace(node, args=(value,), type=replace(node.type, dtype=value.dtype))
        elif node.op == 'window':
            if node.attr('size') != 1 or any(node.attr('padding')):
                return None
            key = [slice(None)] * len(value.shape)
            key[node.attr('axis')] = slice(None, None, node.attr('stride'))
            value = value[(*key, None)]
        else:
            if [d for d in value.shape if d != 1] != [d for d in node.shape if d != 1]:
                return None
            if value.shape != node.shape:
                key, axis = [], 0
                for dim in node.shape:
                    if dim == 1:
                        key.append(None)
                    else:
                        while value.shape[axis] == 1:
                            key.append(0)
                            axis += 1
                        key.append(slice(None))
                        axis += 1
                value = value[tuple(key + [0] * (len(value.shape) - axis))]
    return replace(value.cast('f32'), source=widening.source) if widening is not None else value


def _intermediate_layout(plan):
    """Reuse only storage ordered by existing nonempty tensor dependencies."""
    from .runtime import workspace_layout
    ids = plan.intermediate_ids
    nodes = plan.kernel.nodes
    sizes = {i: math.prod(nodes[i].shape) * nodes[i].dtype.itemsize for i in ids}
    for i, pitch in getattr(plan, '_row_pitches', ()):
        sizes[i] = (nodes[i].shape[0] - 1) * pitch + nodes[i].shape[1] * nodes[i].dtype.itemsize
    original, original_bytes = workspace_layout(sizes[i] for i in ids)
    if len(ids) < 2:
        return original, original_bytes
    producers, ancestors, users = {}, [], {i: 0 for i in ids}
    for index, stage in enumerate(plan.stages):
        before = 0
        for source, target in plan.dependencies:
            if target == index:
                before |= (1 << source) | ancestors[source]
        for _, node in stage.inputs:
            if node in producers and math.prod(nodes[node].shape):
                source = producers[node]
                before |= (1 << source) | ancestors[source]
            if node in users:
                users[node] |= 1 << index
        ancestors.append(before)
        for node in stage.outputs:
            producers[node] = index
            if node in users:
                users[node] |= 1 << index
    # A lexical last-use is insufficient: independent branches may run together.
    # Empty tensors create no runtime memory edge and cannot prove ordering.
    adjacent = {i: set() for i in ids}
    for position, left in enumerate(ids):
        if not sizes[left]:
            continue
        for right in ids[position + 1:]:
            if not sizes[right]:
                continue
            left_before = users[left] & ~ancestors[producers[right]] == 0
            right_before = users[right] & ~ancestors[producers[left]] == 0
            if not left_before and not right_before:
                adjacent[left].add(right)
                adjacent[right].add(left)
    offsets = {}
    for node in sorted(ids, key=lambda i: (-sizes[i], i)):
        offset = 0
        if sizes[node]:
            occupied = sorted((offsets[i], offsets[i] + sizes[i])
                              for i in adjacent[node] if i in offsets)
            for start, stop in occupied:
                if offset + sizes[node] <= start:
                    break
                if offset < stop:
                    offset = (stop + 63) // 64 * 64
        offsets[node] = offset
    if getattr(plan, '_compact_storage', True):
        from .storage_placement import compact_offsets
        offsets = compact_offsets(sizes, adjacent, offsets)
    size = (max((offsets[i] + sizes[i] for i in ids), default=0) + 63) // 64 * 64
    if size >= original_bytes:
        return original, original_bytes
    return tuple(offsets[i] for i in ids), size


@dataclass(frozen=True)
class ExpressionPartition:
    """Replayable compiler choice; node indices refer to the CSE expression."""

    vector_schedule: Schedule
    materialize: tuple = ()
    reuse_preparations: bool = False
    column_major: tuple = ()
    _reuse_scratch: bool = field(default=False, repr=False)
    _serial_stages: bool = field(default=False, repr=False)
    _bounded_preparation: bool = field(default=False, repr=False)
    _pack_fanout: bool = field(default=False, repr=False)
    _shared_demand: bool = field(default=False, repr=False)
    _shared_producers: bool = field(default=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.vector_schedule, Schedule) or self.vector_schedule.matrix_engine != 'sve':
            raise ValueError('expression partition requires an SVE vector schedule')
        if (not isinstance(self.materialize, (tuple, list))
                or any(type(i) is not int or i < 0 for i in self.materialize)
                or list(self.materialize) != sorted(set(self.materialize))):
            raise ValueError('materialize requires sorted unique nonnegative node indices')
        object.__setattr__(self, 'materialize', tuple(self.materialize))
        if type(self.reuse_preparations) is not bool:
            raise ValueError('reuse_preparations must be Boolean')
        if type(self._reuse_scratch) is not bool:
            raise ValueError('scratch reuse choice must be Boolean')
        if type(self._serial_stages) is not bool:
            raise ValueError('serial stage choice must be Boolean')
        if type(self._bounded_preparation) is not bool or (self._bounded_preparation and not self.reuse_preparations):
            raise ValueError('bounded preparation requires preparation reuse')
        if type(self._pack_fanout) is not bool or (self._pack_fanout and not self.reuse_preparations):
            raise ValueError('packed fanout requires preparation reuse')
        if type(self._shared_demand) is not bool:
            raise ValueError('shared demand choice must be Boolean')
        if type(self._shared_producers) is not bool:
            raise ValueError('shared producer choice must be Boolean')
        if (not isinstance(self.column_major, (tuple, list))
                or any(type(i) is not int or i < 0 for i in self.column_major)
                or list(self.column_major) != sorted(set(self.column_major))):
            raise ValueError('column_major requires sorted unique nonnegative node indices')
        object.__setattr__(self, 'column_major', tuple(self.column_major))

    def to_dict(self):
        if self._shared_producers:
            base = replace(self, _shared_producers=False).to_dict()
            return dict(base, version=9, producer_evaluation='shared-ready',
                        producer_base_version=base['version'])
        if self._shared_demand:
            base = replace(self, _shared_demand=False).to_dict()
            return dict(base, version=8, representation='closed-affine-demand', base_version=base['version'])
        if self._pack_fanout:
            return dict(version=7, operand_storage='shared-packed',
                        preparation_window='one-predecessor' if self._bounded_preparation else 'unbounded',
                        stage_execution='serial' if self._serial_stages else 'inherited',
                        vector_schedule=self.vector_schedule.to_dict(), materialize=list(self.materialize),
                        reuse_preparations=True, column_major=list(self.column_major),
                        scratch_reuse='dependency-lifetimes' if self._reuse_scratch else 'separate')
        if self._bounded_preparation:
            return dict(version=6, preparation_window='one-predecessor',
                        stage_execution='serial' if self._serial_stages else 'inherited',
                        vector_schedule=self.vector_schedule.to_dict(), materialize=list(self.materialize),
                        reuse_preparations=True, column_major=list(self.column_major),
                        scratch_reuse='dependency-lifetimes' if self._reuse_scratch else 'separate')
        if self._serial_stages:
            return dict(version=5, stage_execution='serial',
                        vector_schedule=self.vector_schedule.to_dict(), materialize=list(self.materialize),
                        reuse_preparations=self.reuse_preparations, column_major=list(self.column_major),
                        scratch_reuse='dependency-lifetimes' if self._reuse_scratch else 'separate')
        if self._reuse_scratch:
            return dict(version=4, vector_schedule=self.vector_schedule.to_dict(),
                        materialize=list(self.materialize), reuse_preparations=self.reuse_preparations,
                        column_major=list(self.column_major), scratch_reuse='dependency-lifetimes')
        return dict(version=3 if self.column_major else (2 if self.reuse_preparations else 1),
                    vector_schedule=self.vector_schedule.to_dict(), materialize=list(self.materialize),
                    **({'reuse_preparations': self.reuse_preparations,
                        'column_major': list(self.column_major)} if self.column_major else
                       ({'reuse_preparations': True} if self.reuse_preparations else {})))

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError('invalid expression partition record')
        if type(data.get('version')) is int and data['version'] == 9:
            if (data.get('producer_evaluation') != 'shared-ready'
                    or type(data.get('producer_base_version')) is not int
                    or data['producer_base_version'] not in range(1, 9)):
                raise ValueError('invalid shared producer partition record')
            base = {k: v for k, v in data.items() if k not in ('producer_evaluation', 'producer_base_version')}
            base['version'] = data['producer_base_version']
            return replace(cls.from_dict(base), _shared_producers=True)
        if type(data.get('version')) is int and data['version'] == 8:
            if (data.get('representation') != 'closed-affine-demand'
                    or type(data.get('base_version')) is not int or data['base_version'] not in range(1, 8)):
                raise ValueError('invalid demand representation record')
            base = {k:v for k,v in data.items() if k not in ('representation', 'base_version')}
            base['version'] = data['base_version']
            return replace(cls.from_dict(base), _shared_demand=True)
        if type(data.get('version')) is int and data['version'] == 7:
            if (set(data) != {'version', 'operand_storage', 'preparation_window', 'stage_execution',
                              'vector_schedule', 'materialize', 'reuse_preparations', 'column_major', 'scratch_reuse'}
                    or data['operand_storage'] != 'shared-packed'
                    or data['preparation_window'] not in ('one-predecessor', 'unbounded')
                    or data['stage_execution'] not in ('serial', 'inherited')
                    or data['reuse_preparations'] is not True
                    or data['scratch_reuse'] not in ('dependency-lifetimes', 'separate')):
                raise ValueError('invalid packed-operand partition record')
            return cls(Schedule(**data['vector_schedule']), data['materialize'], True, data['column_major'],
                       _reuse_scratch=data['scratch_reuse']=='dependency-lifetimes',
                       _serial_stages=data['stage_execution']=='serial',
                       _bounded_preparation=data['preparation_window']=='one-predecessor', _pack_fanout=True)
        if type(data.get('version')) is int and data['version'] == 6:
            if (set(data) != {'version', 'preparation_window', 'stage_execution', 'vector_schedule',
                              'materialize', 'reuse_preparations', 'column_major', 'scratch_reuse'}
                    or data['preparation_window'] != 'one-predecessor'
                    or data['stage_execution'] not in ('serial', 'inherited')
                    or data['reuse_preparations'] is not True
                    or data['scratch_reuse'] not in ('dependency-lifetimes', 'separate')):
                raise ValueError('invalid bounded-preparation partition record')
            return cls(Schedule(**data['vector_schedule']), data['materialize'], True, data['column_major'],
                       _reuse_scratch=data['scratch_reuse']=='dependency-lifetimes',
                       _serial_stages=data['stage_execution']=='serial', _bounded_preparation=True)
        if type(data.get('version')) is int and data['version'] == 5:
            if (set(data) != {'version', 'stage_execution', 'vector_schedule', 'materialize',
                              'reuse_preparations', 'column_major', 'scratch_reuse'}
                    or data['stage_execution'] != 'serial'
                    or data['scratch_reuse'] not in ('dependency-lifetimes', 'separate')):
                raise ValueError('invalid serial-stage partition record')
            return cls(Schedule(**data['vector_schedule']), data['materialize'],
                       data['reuse_preparations'], data['column_major'],
                       _reuse_scratch=data['scratch_reuse']=='dependency-lifetimes', _serial_stages=True)
        if type(data.get('version')) is int and data['version'] == 4:
            if (set(data) != {'version', 'vector_schedule', 'materialize', 'reuse_preparations',
                              'column_major', 'scratch_reuse'}
                    or data['scratch_reuse'] != 'dependency-lifetimes'):
                raise ValueError('invalid expression partition record')
            return cls(Schedule(**data['vector_schedule']), data['materialize'],
                       data['reuse_preparations'], data['column_major'], _reuse_scratch=True)
        if type(data.get('version')) is int and data['version'] == 3:
            if (set(data) != {'version', 'vector_schedule', 'materialize', 'reuse_preparations', 'column_major'}
                    or not data['column_major']):
                raise ValueError('invalid expression partition record')
            return cls(Schedule(**data['vector_schedule']), data['materialize'],
                       data['reuse_preparations'], data['column_major'])
        shared = data.get('version') == 2
        if (set(data) != {'version', 'vector_schedule', 'materialize'} | ({'reuse_preparations'} if shared else set())
                or type(data['version']) is not int or data['version'] not in (1, 2)
                or (shared and data['reuse_preparations'] is not True)):
            raise ValueError('invalid expression partition record')
        return cls(Schedule(**data['vector_schedule']), data['materialize'], shared)


@dataclass(frozen=True)
class ExpressionStage:
    kernel: Kernel
    schedule: Schedule
    # Input name -> canonical expression node index; outputs use the same indices.
    inputs: tuple
    outputs: tuple


@dataclass(frozen=True)
class CompositionPlan:
    kernel: Kernel
    stages: tuple
    estimate: object
    backend: str
    target: object
    dependencies: tuple = ()
    column_major: tuple = ()
    _reuse_scratch: bool = field(default=False, repr=False)
    _compact_storage: bool = field(default=True, repr=False)
    _row_pitches: tuple = field(default=(), repr=False)

    def intermediate_view(self, node_id, offset):
        from .tensor_metadata import _TensorView
        node = self.kernel.nodes[node_id]
        size = node.dtype.itemsize
        if node_id in self.column_major:
            return _TensorView('workspace', node.shape, (size, size * node.shape[0]), size, offset)
        for index, pitch in self._row_pitches:
            if index == node_id:
                return _TensorView('workspace', node.shape, (pitch, size), size, offset)
        return _TensorView.contiguous('workspace', node.shape, size, offset)

    @property
    def group(self):
        return KernelGroup(self.kernel.name + '_composition', tuple(s.kernel for s in self.stages))

    @property
    def output_ids(self):
        indices = {n: i for i, n in enumerate(self.kernel.nodes)}
        return tuple(indices[n] for n in self.kernel.outputs)

    @property
    def intermediate_ids(self):
        outputs = set(self.output_ids)
        return tuple(i for stage in self.stages for i in stage.outputs if i not in outputs)

    @property
    def intermediate_layout(self):
        return _intermediate_layout(self)

    @property
    def scratch_layout(self):
        if not self._reuse_scratch:
            return self.estimate.workspace_offsets, self.estimate.workspace_bytes
        from .composition_storage import scratch_layout
        return scratch_layout(self)

    @property
    def workspace_bytes(self):
        return self.intermediate_layout[1] + self.scratch_layout[1]

    @property
    def compilation_estimate(self):
        from .runtime import CompilationEstimate
        members = self.estimate.members
        hashes = tuple(sorted({h for m in members for h in m.source_hashes}))
        return CompilationEstimate(self.workspace_bytes, sum(m.source_bytes for m in members),
                                   self.estimate.task_count, len(hashes), hashes)

    @property
    def direct_schedule(self):
        """Prove that one stage has exactly the original expression's public ABI."""
        if len(self.stages) != 1 or self.intermediate_ids:
            return None
        stage = self.stages[0]
        if stage.outputs != self.output_ids or len(set(self.output_ids)) != len(self.output_ids):
            return None
        inputs = tuple((n.attr('name'), i) for i, n in enumerate(self.kernel.nodes) if n.op in {'input', 'buffer_input'})
        if len(stage.inputs) != len(inputs) or dict(stage.inputs) != dict(inputs):
            return None
        original = self.kernel.to_dict(include_sources=False)
        child = stage.kernel.to_dict(include_sources=False)
        child['name'] = original['name']
        if child != original:
            return None
        return stage.schedule

    def build(self, compiler, *, pool, workspace_limit=None):
        if workspace_limit is not None:
            if type(workspace_limit) is not int or workspace_limit < 0:
                raise ValueError('composition workspace_limit must be nonnegative')
            if self.workspace_bytes > workspace_limit:
                raise ValueError('composition workspace exceeds workspace_limit')
        if len(pool.cpus) != self.estimate.workers:
            pool = pool._worker_view(self.estimate.workers)
        executable = compiler.build_group(self.group, schedules=tuple(s.schedule for s in self.stages),
                                         backend=self.backend, target=self.target, pool=pool)
        if executable.estimate != self.estimate:
            raise ValueError('composition compilation differs from inspection')
        return CompiledComposition(self, executable)


def plan_composition(kernel, *, compiler, target, matrix_schedule=None, vector_schedule=None,
                     backend='llvm', workers=None, materialize=(), column_major=(), _pack_fanout=False,
                     _shared_demand=False, _shared_producers=False, _recorded_tiles=None):
    """Inspect actual lowering; never compile, execute, or predict performance.

    Symbolic dimensions must first be bound with Kernel.bind. Control-flow
    regions stay atomic. Unsupported matrix contracts fail explicitly; there
    is no hidden library dispatch or precision-changing fallback.
    """
    if not isinstance(kernel, Kernel): raise TypeError('expected Kernel expression')
    if type(_pack_fanout) is not bool: raise TypeError('packed fanout choice must be Boolean')
    if type(_shared_demand) is not bool: raise TypeError('shared demand choice must be Boolean')
    if type(_shared_producers) is not bool: raise TypeError('shared producer choice must be Boolean')
    if not kernel.is_concrete: raise ValueError('bind symbolic expression before composition planning')
    if backend not in ('llvm', 'c'): raise ValueError('backend must be llvm or c')
    target.require('sve')
    if target.sve_bits is None: raise ValueError('composition requires a verified SVE length')
    lanes = target.sve_bits // 32
    matrix_lanes = (target.sme_bits or target.sve_bits) // 32
    automatic_matrix = matrix_schedule is None
    automatic_vector = vector_schedule is None
    matrix_schedule = matrix_schedule or Schedule(matrix_engine='sme', tile=(matrix_lanes, 2*matrix_lanes, 32),
                                                  output_layout='strided')
    vector_schedule = vector_schedule or Schedule(matrix_engine='sve', tile=(1, 2*lanes, 1),
                                                  output_layout='strided', workspace_reuse=True)
    if not isinstance(matrix_schedule, Schedule) or matrix_schedule.matrix_engine != 'sme':
        raise ValueError('matrix_schedule must select SME')
    if not isinstance(vector_schedule, Schedule) or vector_schedule.matrix_engine != 'sve':
        raise ValueError('vector_schedule must select SVE')
    if matrix_schedule.math_mode != vector_schedule.math_mode:
        raise ValueError('composition schedules must share one math_mode')
    kernel = common_subexpressions(kernel)
    if _shared_demand:
        from .shared_demand import propagate_shared_slices
        kernel = common_subexpressions(propagate_shared_slices(kernel))
    if (matrix_schedule.bf16_mode == 'sme-standard'
            and not any(n.op in _MATRICES and n.args[0].dtype.value == 'bf16' for n in kernel.nodes)):
        raise ValueError('sme-standard composition requires a BF16 matrix product')
    partition = ExpressionPartition(vector_schedule, materialize, column_major=column_major)
    materialize, column_major = partition.materialize, partition.column_major
    if any(i >= len(kernel.nodes) or kernel.nodes[i].op not in _MATRICES for i in materialize):
        raise ValueError('materialize boundaries must identify canonical matrix nodes')

    def finish(stages, dependencies=()):
        from .composition_layout import _layout_stages
        stages = _layout_stages(kernel, tuple(stages), column_major)
        if automatic_matrix:
            from .auto_schedule import _default_stage_geometry
            private = ({i for i, n in enumerate(kernel.nodes) if n not in kernel.outputs}
                       - set(column_major) if automatic_vector else set())
            stages = _default_stage_geometry(stages, compiler, target, backend, _recorded_tiles, private=private)
        from .composition_schedule import default_stage_parallelism
        stages = default_stage_parallelism(stages, compiler=compiler, target=target,
            backend=backend, workers=workers, automatic_matrix=automatic_matrix,
            automatic_vector=automatic_vector)
        group = KernelGroup(kernel.name + '_composition', tuple(stage.kernel for stage in stages))
        estimate = compiler.inspect_group(group, schedules=tuple(stage.schedule for stage in stages),
                                          backend=backend, target=target, workers=workers)
        return CompositionPlan(kernel, stages, estimate, backend, target, dependencies, column_major)
    if (any(node.op == 'assertion' or node.op.startswith('memory_') for node in kernel.semantic_nodes)
            and any(node.op in _MATRICES for node in kernel.nodes)):
        from .composition_effects import partition_effects
        stages, dependencies = partition_effects(kernel, compiler, target, matrix_schedule, vector_schedule, backend)
        return finish(stages, dependencies)
    indices = {n: i for i, n in enumerate(kernel.nodes)}
    consumers, ancestors = {n: set() for n in kernel.nodes}, {}
    for node in kernel.nodes:
        for arg in node.args: consumers[arg].add(node)
        ancestors[node] = {node}.union(*(ancestors[a] for a in node.args))
    roots, materialized, stages = set(kernel.outputs), {}, []
    from .sme_operand_fusion import shared_operands
    packed_shared = shared_operands(kernel, consumers, ancestors) if _pack_fanout else set()
    input_ids = {n.attr('name'): indices[n] for n in kernel.inputs}
    used_names = set(input_ids)
    matrix_views = {}
    layout_boundaries = {node for i, node in enumerate(kernel.nodes) if i in column_major}

    def rewrite(outputs):
        memo = dict(materialized)
        def visit(node):
            if node not in memo:
                args = matrix_views.get(node, node.args)
                memo[node] = replace(node, args=tuple(visit(a) for a in args))
            return memo[node]
        child = Kernel(kernel.name + '_stage_' + str(len(stages)), tuple(visit(n) for n in outputs),
                       locations=kernel.locations)
        return child

    def inspect(child, schedule):
        return compiler.inspect(child, schedule=schedule, target=target, backend=backend)

    def publish(outputs, schedule, child=None):
        child = child or rewrite(outputs)
        inspect(child, schedule)
        inputs = tuple((n.attr('name'), input_ids[n.attr('name')]) for n in child.inputs)
        stages.append(ExpressionStage(child, schedule, inputs, tuple(indices[n] for n in outputs)))
        for node in outputs:
            name = '_aks_value_' + str(indices[node])
            while name in used_names: name += '_'
            used_names.add(name)
            input_ids[name] = indices[node]
            materialized[node] = replace(input_tensor(name, node.shape, node.dtype),
                                         source=replace(node.source, regions=()))

    def publish_producers(outputs):
        from .composition_producers import shared_producer_group
        outputs = tuple(dict.fromkeys(node for node in outputs if node not in materialized))
        if _shared_producers and len(outputs) > 1:
            child = rewrite(outputs)
            if shared_producer_group(child):
                try:
                    combined = inspect(child, vector_schedule)
                    separate = sum(inspect(rewrite((node,)), vector_schedule).workspace_bytes
                                   for node in outputs)
                except (ValueError, NotImplementedError):
                    pass
                else:
                    if combined.workspace_bytes <= separate:
                        publish(outputs, vector_schedule, child)
                        return
        for node in outputs:
            publish((node,), vector_schedule)

    for dot in (n for n in kernel.nodes if n.op in _MATRICES):
        from .sme_operand_fusion import computed_operand, computed_half_operand, computed_int8_operand, widened_input
        stage_schedule = (replace(matrix_schedule, bf16_mode='strict')
                          if dot.args[0].dtype.value != 'bf16' else matrix_schedule)
        pending, required, operands = [], [], []
        # Keep strided operand views as views, materializing only their producers.
        for operand in dot.args:
            base = operand
            while base.op in _VIEWS and base not in materialized: base = base.args[0]
            view = (_matrix_input_view(operand, materialized, layout_boundaries) if base not in materialized
                    and base.op in {'reshape', 'window', 'cast'} else None)
            operands.append(operand if view is None else view)
            if view is not None:
                pending.append(base)
                continue
            if base.op not in {'input', 'constant'} and base not in materialized:
                private = all(n not in roots and consumers[n] <= ancestors[dot]
                              for n in ancestors[base] if n.op not in {'input', 'constant'} | _VIEWS)
                eligible = ((dot.op == 'matmul' and (computed_operand(operand) or computed_half_operand(operand)))
                            or (dot.op == 'batched_matmul' and widened_input(operand))
                            or (dot.op in ('matmul', 'block_scaled_matmul') and computed_int8_operand(operand)))
                if eligible and (private or operand in packed_shared):
                    pending.append(base)
                else:
                    required.append(base)
        publish_producers(required)
        if tuple(operands) != dot.args:
            matrix_views[dot] = tuple(operands)
        outputs, region, child = (dot,), {dot}, rewrite((dot,))
        # BF16 consent applies only to BF16 products, not neighboring FP32 stages.
        try:
            inspect(child, stage_schedule)
        except (ValueError, NotImplementedError):
            if not pending:
                raise
            matrix_views.pop(dot, None)
            publish_producers(pending)
            child = rewrite((dot,))
            inspect(child, stage_schedule)
        changed = indices[dot] not in materialize
        while changed:
            changed = False
            for candidate in kernel.nodes[indices[dot]+1:]:
                if candidate in region or candidate.op in _MATRICES or dot not in ancestors[candidate]:
                    continue
                expanded = region | {n for n in ancestors[candidate] if dot in ancestors[n]}
                # Export all live boundaries, including roots consumed inside
                # the region and values read by unsupported/outside branches.
                live = {n for n in expanded if n in roots or not consumers[n] <= expanded}
                boundary = tuple(dict.fromkeys(n for n in kernel.outputs if n in live))
                boundary += tuple(n for n in kernel.nodes if n in live and n not in roots)
                trial = rewrite(boundary)
                if sum(n.op in _MATRICES for n in trial.nodes) != 1: continue
                try:
                    inspect(trial, stage_schedule)
                except (ValueError, NotImplementedError):
                    continue
                outputs, region, child, changed = boundary, expanded, trial, True
            # Adding a reduction can make an earlier multi-output region legal;
            # revisit rejected boundaries until the monotonically growing region settles.
        publish(outputs, stage_schedule, child)

    remaining = tuple(dict.fromkeys(n for n in kernel.outputs if n not in materialized))
    if remaining: publish(remaining, vector_schedule)
    return finish(stages)


@dataclass(frozen=True)
class CompiledComposition:
    plan: CompositionPlan
    executable: object
    _preparation: object = field(default=None, repr=False, compare=False)

    @property
    def kernel(self): return self.plan.kernel

    @property
    def workspace_bytes(self):
        return self.plan.workspace_bytes if self._preparation is None else self._preparation.workspace_bytes

    @property
    def artifact_children(self):
        children = self.executable.children
        if self._preparation is not None:
            children = (*children, *(binary for _, _, binary in self._preparation.stages))
        return children

    def prepare(self, *, outputs=None, workspace=None, policy='auto', buffer_checks='python',
                dispatch='ctypes', **inputs):
        arrays, destinations, scratch, outputs, workspace = _prepare_composition_buffers(
            self.plan, inputs, outputs, workspace, required_bytes=self.workspace_bytes)
        options = dict(outputs=destinations, workspace=scratch, policy=policy,
                       buffer_checks=buffer_checks, dispatch=dispatch, dependencies=self.plan.dependencies)
        if self.plan._reuse_scratch:
            graph = self.executable._prepare_with_layout(arrays, self.plan.scratch_layout, **options)
        else:
            graph = self.executable.prepare(arrays, **options)
        graph._retain_buffer_metadata((workspace, *inputs.values(), *outputs))
        if self._preparation is not None:
            graph = self._preparation.bind(self.plan, inputs, outputs, graph, workspace,
                                          buffer_checks=buffer_checks, dispatch=dispatch)
        return PreparedComposition(graph, outputs)


def _prepare_composition_buffers(plan, inputs, outputs, workspace, *, required_bytes=None):
    """Bind private temporaries, retaining repeated results as one output root.

    Multi-stage output/input aliasing is rejected: a root may be written before
    a later stage finishes reading an original input.
    """
    from .graph import _overlap
    from .output_layout import validate_output_view
    from .runtime import permits_inplace
    plan.kernel.input_bindings(inputs)
    if outputs is None:
        allocated = {i: np.empty(plan.kernel.nodes[i].shape, plan.kernel.nodes[i].dtype.numpy_name)
                     for i in set(plan.output_ids)}
        outputs = tuple(allocated[i] for i in plan.output_ids)
    else:
        outputs = tuple(outputs)
    if len(outputs) != len(plan.output_ids): raise ValueError('composition output count differs')
    root_values = {}
    for i, array in zip(plan.output_ids, outputs):
        node = plan.kernel.nodes[i]
        if (not isinstance(array, np.ndarray) or array.shape != node.shape or
                array.dtype != np.dtype(node.dtype.numpy_name)):
            raise ValueError('composition output type or shape mismatch')
        validate_output_view(array)
        if i in root_values and root_values[i] is not array:
            raise ValueError('repeated expression outputs require the same output array')
        if any(_overlap(array, other) for j, other in root_values.items() if j != i):
            raise ValueError('composition outputs must not overlap')
        if (len(plan.stages) > 1 or not permits_inplace(plan.kernel)) and any(
                _overlap(array, other) for other in inputs.values()):
            raise ValueError('composition outputs must not overlap inputs')
        root_values[i] = array
    required_bytes = plan.workspace_bytes if required_bytes is None else required_bytes
    if workspace is None: workspace = np.empty((required_bytes+7) // 8, dtype=np.uint64).view(np.uint8)
    if (type(workspace) is not np.ndarray or workspace.dtype != np.dtype('u1') or
            not workspace.flags.c_contiguous or not workspace.flags.writeable or
            workspace.ctypes.data % 8 or workspace.nbytes < required_bytes):
        raise ValueError('composition workspace must be writable contiguous 8-byte-aligned uint8 storage')
    if any(_overlap(workspace, a) for a in (*inputs.values(), *outputs)):
        raise ValueError('composition workspace must not overlap tensors')
    storage = workspace.reshape(-1)
    offsets, intermediate_bytes = plan.intermediate_layout
    intermediates = {}
    for i, offset in zip(plan.intermediate_ids, offsets):
        node = plan.kernel.nodes[i]
        intermediates[i] = np.ndarray(node.shape, dtype=node.dtype.numpy_name, buffer=storage, offset=offset,
                                     strides=plan.intermediate_view(i, offset).strides)
    arrays, destinations = _composition_bindings(plan, inputs, root_values, intermediates)
    scratch = storage[intermediate_bytes:intermediate_bytes+plan.scratch_layout[1]]
    return arrays, destinations, scratch, outputs, workspace


def _composition_bindings(plan, inputs, roots, intermediates):
    """One stage wiring for actual buffers and allocation-free metadata views."""
    values = {i: inputs[n.attr('name')] for i, n in enumerate(plan.kernel.nodes) if n.op in {'input', 'buffer_input'}}
    arrays, destinations = [], []
    for stage in plan.stages:
        arrays.append({name: values[i] for name, i in stage.inputs})
        out = tuple(roots[i] if i in roots else intermediates[i] for i in stage.outputs)
        destinations.append(out)
        values.update(zip(stage.outputs, out))
    return arrays, destinations


@dataclass(frozen=True)
class PreparedComposition:
    graph: object
    outputs: tuple

    def __call__(self):
        self.graph()
        return self.outputs

    def reuse_preparations(self, *, compiler=None, workspace=None, workspace_limit=None,
                          buffer_checks='python', dispatch='ctypes', write_scope='submission'):
        """Return a composition with per-submission graph or loop packing reuse."""
        plan = self.graph.inspect_preparations(compiler=compiler, write_scope=write_scope)
        return PreparedComposition(plan.prepare(workspace=workspace, workspace_limit=workspace_limit,
            buffer_checks=buffer_checks, dispatch=dispatch), self.outputs)
