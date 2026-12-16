"""Compiler-owned producer/consumer programs for one shared preparation launch.

These programs are internal stages, not independently callable semantic kernels.
The runtime retains the input bindings and workspace across preparation and
computation. Staged entries require all producers before any consumer; ready
programs may instead use the validated per-consumer preparation dependencies.
"""

from dataclasses import dataclass, replace

from .preparation import plan_preparations
from .lowering import Instruction, Value


@dataclass(frozen=True)
class PreparationStage:
    role: str
    task: int
    region: int | None
    program: object
    shard: int = 0
    shards: int = 1


@dataclass(frozen=True)
class PreparationStages:
    plan: object
    producers: tuple
    consumers: tuple


def _relocate(program, mapping, workspace_bytes):
    references = {name: (base, unit, addend)
                  for name, base, unit, addend in program.workspace_references}
    if len(references) != len(program.workspace_references):
        raise ValueError('duplicate workspace reference names')
    found, relocated = set(), []

    def rewrite(block):
        result = []
        for ins in block:
            attrs = dict(ins.attrs)
            name = None if ins.result is None else ins.result.name
            if name in references:
                base, unit, addend = references[name]
                if (ins.op != 'constant' or type(unit) is not int or unit <= 0
                        or base not in mapping or base % unit or mapping[base] % unit
                        or attrs.get('value') != base // unit + addend):
                    raise ValueError('invalid workspace relocation reference')
                if name in found:
                    raise ValueError('duplicate workspace constant definition')
                found.add(name)
                attrs['value'] = mapping[base] // unit + addend
                relocated.append((name, mapping[base], unit, addend))
            if 'workspace' in attrs:
                base = attrs['workspace']
                if base not in mapping:
                    raise ValueError('unmapped direct workspace reference')
                attrs['workspace'] = mapping[base]
            nested = rewrite(ins.body) if ins.body else []
            if type(ins) is Instruction:
                result.append(Instruction(ins.op, ins.result, ins.args, attrs, nested,
                                          operand_preparation=ins.operand_preparation))
            else:
                result.append(replace(ins, attrs=attrs, body=nested))
        return result

    setup, body = rewrite(program.setup), rewrite(program.body)
    if found != references.keys():
        raise ValueError('workspace reference has no constant definition')
    return replace(program, setup=setup, body=body, workspace_bytes=workspace_bytes,
                   workspace_plan=None,
                   preparations=tuple(replace(r, buffer=mapping[r.buffer]) for r in program.preparations),
                   allocations=tuple((mapping[b], size, pinned) for b, size, pinned in program.allocations),
                   workspace_references=tuple(relocated))


def _select(program, setup, body):
    names = set()

    def collect(block):
        for ins in block:
            if ins.result is not None:
                names.add(ins.result.name)
            collect(ins.body)

    collect(setup)
    collect(body)
    return replace(program, setup=setup, body=body, preparations=(),
                   workspace_references=tuple(ref for ref in program.workspace_references if ref[0] in names))


def _split_vector_preparation(program, region, shard, splits):
    """Partition independent outer packing loops, retaining their packed offsets.

    Only compiler-owned vector-view and raw cache-slab word packing is accepted. Its outer loop
    iterations write disjoint source-index regions through a bijective packed
    layout; alternative guarded paths and tail loops cover disjoint regions too.
    No arbitrary user loop or reduction may enter this transformation.
    """
    layout = dict(region.layout)
    words = (layout.get('kind') == 'sme-words' and layout.get('storage') in ('i8','f16','bf16')
             and layout.get('cache_k') and not layout.get('scale_k'))
    if not words and (layout.get('kind')!='vector-view' or layout.get('storage') not in ('f32','f64')):
        raise NotImplementedError('preparation_splits requires FP32 vector-view or FP64 vector-view packing')
    names = set()
    def collect(block):
        for ins in block:
            if ins.result is not None: names.add(ins.result.name)
            if 'iv' in ins.attrs: names.add(ins.attrs['iv'].name)
            collect(ins.body)
    collect(program.body)
    counter = 0
    def fresh():
        nonlocal counter
        while True:
            name = 'prep_chunk_'+str(counter)
            counter += 1
            if name not in names:
                names.add(name)
                return Value(name,'i64')
    def rewrite(block):
        result = []
        for ins in block:
            if ins.op=='for':
                extent = ins.attrs.get('extent')
                if type(extent) is not int or extent<0 or ins.attrs['iv'].dtype!='i64':
                    raise NotImplementedError('shared packing split requires a static outer loop')
                begin, end = extent*shard//splits, extent*(shard+1)//splits
                iv, offset = fresh(), fresh()
                body = [Instruction('constant',result=offset,attrs={'value':begin}),
                        Instruction('add',result=ins.attrs['iv'],args=(iv,offset)), *ins.body]
                result.append(replace(ins,attrs={**ins.attrs,'iv':iv,'extent':end-begin},body=body))
            elif ins.op in ('if','arm_stream'):
                result.append(replace(ins,body=rewrite(ins.body)))
            else:
                if ins.body or ins.op.startswith('pack_store') or ins.op in (
                        'pack_copy4bytes','arm_workspace_store_i32','arm_f64_panel_store'):
                    raise NotImplementedError('shared packing has an unpartitioned write or control region')
                result.append(ins)
        return result
    return _select(program,[],rewrite(program.body))


def lower_preparation_stages(partition, programs, *, splits=1, fuse_private=False, word_task_shape=None):
    """Generate one producer per exact input/layout and one consumer per task.

    Recompute the validated plan from the lowered programs; do not trust external
    stage offsets. All programs address the same launch-owned workspace base.
    """
    if type(splits) is not int or splits<1: raise ValueError('invalid preparation split count')
    if type(fuse_private) is not bool: raise ValueError('fuse_private must be boolean')
    programs = tuple(programs)
    plan = plan_preparations(partition, programs)
    data = plan.to_dict()
    mappings = [{} for _ in programs]

    def bind(task, base, offset):
        if base in mappings[task] and mappings[task][base] != offset:
            raise ValueError('conflicting workspace relocation')
        mappings[task][base] = offset

    for group in data['preparations']:
        for consumer in group['consumers']:
            if group['size']:
                bind(consumer['task'], consumer['buffer'], group['offset'])
    for item in data['private_allocations']:
        bind(item['task'], item['buffer'], item['offset'])
    # Empty allocations may supply constants inside zero-trip loops. Do not
    # override a nonempty allocation sharing their base.
    for task, program in enumerate(programs):
        for base, size, _ in program.allocations:
            if not size:
                mappings[task].setdefault(base, 0)
            elif base not in mappings[task]:
                raise ValueError('allocation missing from shared preparation plan')
    relocated = tuple(_relocate(p, mapping, data['workspace_bytes'])
                      for p, mapping in zip(programs, mappings))
    # Single-consumer regions have no cross-task reuse. Keep their preparation
    # with the consumer; explicit split preparation retains its parallelism.
    local = [g for g in data['preparations'] if fuse_private and splits == 1
             and len(g['consumers']) == 1]
    local_ids = {g['id'] for g in local}
    shared = [g for g in data['preparations'] if g['id'] not in local_ids]
    setup = [[] for _ in programs]
    for group in sorted(local, key=lambda g: (g['producer']['task'], g['producer']['region'])):
        task, index = group['producer']['task'], group['producer']['region']
        program = relocated[task]
        region = program.preparations[index]
        setup[task].extend(program.setup[region.start:region.stop])
    producers = []
    for group in shared:
        source = group['producer']
        task, index = source['task'], source['region']
        program = relocated[task]
        region = program.preparations[index]
        producer = _select(program, [], program.setup[region.start:region.stop])
        shards = splits
        layout = dict(region.layout)
        # Coarsened compute tasks must not reduce operand-packing parallelism.
        if (splits == 1 and word_task_shape and layout.get('kind') == 'sme-words'
                and layout.get('cache_k') and not layout.get('scale_k')):
            axis = layout['axis']
            extent, grain = layout['shape'][axis], word_task_shape[axis]
            shards = (extent + grain - 1) // grain
        for shard in range(shards):
            piece = producer if shards==1 else _split_vector_preparation(producer,region,shard,shards)
            producers.append(PreparationStage('prepare',task,index,piece,shard,shards))
    consumers = tuple(PreparationStage('compute', task, None, _select(program, setup[task], program.body))
                      for task, program in enumerate(relocated))
    split_producers = any(p.shards != 1 for p in producers)
    if splits!=1 or local or split_producers:
        import json
        from .preparation import SharedPreparationPlan
        if local:
            data['local_preparations'] = local
            data['preparations'] = shared
        if splits!=1:
            data['preparation_splits'] = splits
        if splits!=1 or split_producers:
            data['producer_tasks'] = [dict(task=p.task,region=p.region,shard=p.shard,shards=p.shards) for p in producers]
        plan = SharedPreparationPlan(json.dumps(data,sort_keys=True,separators=(',',':')))
    return PreparationStages(plan, tuple(producers), consumers)


def preparation_emitter(stage, backend, *, legacy_c_predicates=False,
                        legacy_c_pointwise_masks=False):
    """Select the exact emitter and ABI view for emission and work inspection."""
    from .arm_codegen import ArmCEmitter, ArmLLVMEmitter, VectorCEmitter, VectorLLVMEmitter
    from .codegen import CEmitter, LLVMEmitter

    def create(emitter_type):
        emitter = emitter_type()
        if isinstance(emitter, ArmCEmitter):
            emitter._legacy_predicate_extents = legacy_c_predicates
        if isinstance(emitter, VectorCEmitter):
            emitter._legacy_pointwise_masks = legacy_c_pointwise_masks
        return emitter

    if backend not in ('c', 'llvm'):
        raise ValueError('stage backend must be c or llvm')
    if stage.role == 'prepare':
        from .sme_outline import stream_regions
        if stream_regions(stage.program):
            emitter = create(ArmCEmitter if backend == 'c' else ArmLLVMEmitter)
            return emitter, replace(stage.program, setup=stage.program.body, body=[])
        def has_vectors(block):
            return any((ins.result is not None and ins.result.dtype.startswith(('vf', 'vi', 'vu', 'vpred', 'vbf')))
                       or has_vectors(ins.body) for ins in block)
        if has_vectors(stage.program.setup) or has_vectors(stage.program.body):
            emitter = create(VectorCEmitter if backend == 'c' else VectorLLVMEmitter)
            return emitter, stage.program
        emitter = CEmitter() if backend == 'c' else LLVMEmitter()
        return emitter, stage.program
    if stage.role != 'compute':
        raise ValueError('unknown preparation stage role')
    sme = stage.program.schedule.matrix_engine == 'sme'
    emitter = (ArmCEmitter if sme else VectorCEmitter) if backend == 'c' else (
        ArmLLVMEmitter if sme else VectorLLVMEmitter)
    return create(emitter), stage.program


def emit_preparation_stage(stage, backend, *, legacy_c_predicates=False,
                           legacy_c_pointwise_masks=False):
    """Emit internal stages; the caller supplies cache identity and launch guards."""
    from .codegen import CEmitter
    emitter, program = preparation_emitter(stage, backend,
        legacy_c_predicates=legacy_c_predicates,
        legacy_c_pointwise_masks=legacy_c_pointwise_masks)
    source = emitter.emit(program)
    # Only scalar preparation needs this extra include; Arm emitters own theirs.
    return '#include <arm_neon.h>\n' + source if stage.role == 'prepare' and type(emitter) is CEmitter else source
