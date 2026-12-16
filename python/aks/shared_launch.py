"""Internal shared preparation binaries and guarded-launch descriptor assembly."""
import ctypes
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from dataclasses import replace

from .arm import lower_sme, lower_sve
from .partition import partition
from .pool import _Task, _Stage, policy_code
from .preparation_lowering import lower_preparation_stages, emit_preparation_stage
from .preparation import SharedPreparationPlan
from .runtime import Executable, PreparedCall
from .target import Target
from .compilation_reuse import active_scope, reuse_emission


def lower_tasks(plan, schedule, target, *, legacy_grid_output=False, legacy_short_stride=False,
                legacy_matvec=False, legacy_fp64_edges=False, legacy_fp64_inactive=False,
                segment_cache=None, legacy_block_plan=False):
    """Reuse identical task IR within this plan, retaining diagnostic locations."""
    lowerer = lower_sme if schedule.matrix_engine == 'sme' else lower_sve
    child = schedule.child_schedule()
    lowered, programs = {}, []
    for task in plan.tasks:
        key = task.kernel.to_json()
        if key not in lowered:
            if legacy_block_plan:
                from .fp64_segmented import lower_shared_task
                segmented = lower_shared_task(task.kernel, child, target, segment_cache)
                lowered[key] = segmented if segmented is not None else lowerer(task.kernel, child, target)
            else:
                from .arm_pipeline import shared_task_program
                lowered[key] = shared_task_program(task.kernel, child, target, segment_cache)
            if legacy_fp64_edges or legacy_fp64_inactive:
                from .sme_fp64 import legacy_program
                historical = legacy_program(task.kernel, child, target, peeled=legacy_fp64_inactive)
                if historical is not None:
                    lowered[key] = historical
            if legacy_matvec:
                from .sve_matvec_k import legacy_program
                historical = legacy_program(task.kernel, child, target)
                if historical is not None:
                    lowered[key] = historical
            if legacy_grid_output:
                from .sme_fp32_grid import legacy_grid_program
                historical = legacy_grid_program(task.kernel, child, target)
                if historical is not None:
                    lowered[key] = historical
            if legacy_short_stride:
                from .layout_traversal import legacy_program
                historical = legacy_program(task.kernel, child, target)
                if historical is not None:
                    lowered[key] = historical
            if not legacy_block_plan and lowered[key].block_plan is None:
                from .arm_pipeline import plan_arm_request, describe_block_program
                _, block, automatic = plan_arm_request(task.kernel, child, target)
                lowered[key] = describe_block_program(lowered[key], child, block, automatic)
        programs.append(lowered[key])
    return tuple(programs)


def lower_shared(kernel, schedule, target, *, legacy_grid_output=False, fuse_private=False,
                 legacy_short_stride=False, legacy_matvec=False, legacy_fp64_edges=False,
                 legacy_fp64_inactive=False, legacy_fp64_segments=False, legacy_block_plan=False):
    from .cache_locality import private_l2_bytes
    historical = legacy_fp64_segments or legacy_fp64_edges or legacy_fp64_inactive
    segment_cache = (private_l2_bytes(target) if not historical and
                     any(node.dtype.value == 'f64' for node in kernel.outputs) else None)
    plan = partition(kernel, schedule)
    programs = lower_tasks(plan, schedule, target, legacy_grid_output=legacy_grid_output,
                           legacy_short_stride=legacy_short_stride, legacy_matvec=legacy_matvec,
                           legacy_fp64_edges=legacy_fp64_edges, legacy_block_plan=legacy_block_plan,
                           legacy_fp64_inactive=legacy_fp64_inactive, segment_cache=segment_cache)
    stages = lower_preparation_stages(plan, programs, splits=schedule.preparation_splits,
                                      fuse_private=fuse_private,
                                      word_task_shape=schedule.cache_block[:2] or None)
    data = stages.plan.to_dict()
    data['target'] = target.to_dict()
    return replace(stages, plan=SharedPreparationPlan(json.dumps(data, sort_keys=True)))


def stage_source(compiler, stage, plan, backend, *, legacy_c_predicates=False,
                 legacy_c_pointwise_masks=False):
    return next(stage_sources(compiler, (stage,), plan, backend,
                              legacy_c_predicates=legacy_c_predicates,
                              legacy_c_pointwise_masks=legacy_c_pointwise_masks))


def _clone_source_records(result):
    from .compilation_reuse import clone_program

    stages, records = result
    programs = {}

    def stage(spec):
        program = spec.program
        if id(program) not in programs:
            programs[id(program)] = clone_program(program)
        return replace(spec, program=programs[id(program)])

    return (replace(stages, producers=tuple(stage(s) for s in stages.producers),
                    consumers=tuple(stage(s) for s in stages.consumers)), deepcopy(records))


@reuse_emission('shared', clone=_clone_source_records)
def shared_source_records(compiler, kernel, backend, schedule, target):
    stages = lower_shared(kernel, schedule, target)
    specs = stages.producers + stages.consumers
    return stages, tuple(stage_sources(compiler, specs, stages.plan, backend))


def stage_sources(compiler, stages, plan, backend, *, legacy_c_predicates=False,
                  legacy_c_pointwise_masks=False):
    """Describe existing stage IR; share metadata only within this launch build."""
    plan_data = plan.to_dict()
    target_data = plan_data.get('target')
    # The stage itself has already been lowered for a concrete vector width.
    # Compilation receives that same target from the caller, not a new host probe.
    target = Target(**target_data) if target_data is not None else None
    if target is None:
        raise ValueError('shared stage plan is missing its lowering target')
    plan_hash = hashlib.sha256(json.dumps(plan_data, sort_keys=True).encode()).hexdigest()
    ordinary = {}
    for stage in stages:
        source = emit_preparation_stage(stage, backend, legacy_c_predicates=legacy_c_predicates,
                                        legacy_c_pointwise_masks=legacy_c_pointwise_masks)
        key = (stage.program.kernel.digest, stage.program.schedule, stage.role,
               stage.program.execution_resources)
        if key not in ordinary:
            metadata = compiler._source_metadata(stage.program, backend, target, source)
            ordinary[key] = (metadata['flags'], metadata)
        flags, metadata = deepcopy(ordinary[key])
        metadata.pop('workspace_plan', None)
        metadata.pop('region_plan', None)
        if 'block_plan' in metadata:
            metadata['origin_block_plan'] = metadata.pop('block_plan')
        metadata.update(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                        workspace_bytes=stage.program.workspace_bytes,
                        preparation_stage=dict(role=stage.role, task=stage.task, region=stage.region,
                            **(dict(shard=stage.shard,shards=stage.shards) if stage.shards!=1 else {}),
                            plan_sha256=plan_hash))
        yield source, flags, metadata


class _StageBinary:
    """No ordinary-call, prepare, native-entry or standalone export interface."""
    _check_target = Executable._check_target

    def __init__(self, stage, library, metadata):
        self.kernel, self.library, self.metadata = stage.program.kernel, Path(library), metadata
        if stage.role == 'prepare':
            self._preparation_inputs = tuple(metadata['metadata'].get('preparation_inputs', range(len(self.kernel.inputs))))
        self._handle = ctypes.CDLL(str(library))
        self._call = self._handle.aks_kernel
        self._call.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
                               ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p]
        self._call.restype = ctypes.c_int
        query = self._handle.aks_workspace_size
        query.argtypes, query.restype = [], ctypes.c_uint64
        self.workspace_bytes = metadata['metadata']['workspace_bytes']
        if query() != self.workspace_bytes:
            raise RuntimeError('internal stage workspace contract mismatch')


def compile_shared_records(compiler, kernel, backend, schedule, target):
    """Build the common stage artifacts before choosing a loaded wrapper."""
    if active_scope(compiler) is None:
        stages = lower_shared(kernel, schedule, target)
        records = stage_sources(compiler, stages.producers + stages.consumers, stages.plan, backend)
    else:
        stages, records = shared_source_records(compiler, kernel, backend, schedule, target)
    compiled = []
    specs = stages.producers + stages.consumers
    for stage, (source, _, metadata) in zip(specs, records):
        library, saved = compiler._build_artifact(source, backend, metadata)
        compiled.append((stage, library, saved))
    return stages, tuple(compiled)


def build_shared(compiler, kernel, backend, schedule, target, pool):
    from .parallel import ParallelExecutable
    stages, records = compile_shared_records(compiler, kernel, backend, schedule, target or pool.target)
    compiled = []
    for stage, library, saved in records:
        binary = _StageBinary(stage, library, saved)
        binary._check_target(pool.target)
        compiled.append(binary)
    count = len(stages.producers)
    return ParallelExecutable(kernel, partition(kernel, schedule), compiled[count:], pool, schedule,
                              shared=(stages, tuple(compiled[:count])))


class _SharedBatch:
    """Only a parent PreparedLaunch may dispatch these compiler-owned stages."""

    def __init__(self, executable, inputs, outputs, workspace):
        self.pool = executable.pool
        self._retained = []
        groups = []
        stages, producers = executable._shared
        for specs, binaries in ((stages.producers, producers), (stages.consumers, executable.children)):
            descriptors = []
            for spec, binary in zip(specs, binaries):
                task = executable.plan.tasks[spec.task]
                bound = task.bind(inputs)
                arrays, views, scratch = Executable._prepare_buffers(binary, bound,
                    tuple(executable.plan.output_view(out, task) for out in outputs), workspace)
                call = PreparedCall(binary, arrays, views, scratch)
                descriptors.append(_Task(ctypes.cast(binary._call, ctypes.c_void_p),
                    call._inputs, call._outputs, call._strides, call._workspace_pointer))
                self._retained.append(call)
            groups.append((_Task * len(descriptors))(*descriptors))
        self._groups = tuple(groups)
        self._native_stages = (_Stage * len(groups))(*(_Stage(tasks, len(tasks),
            policy_code(executable.schedule.task_policy)) for tasks in groups))
