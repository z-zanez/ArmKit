"""Compiler-free replay of invocation-shared grid packing artifacts."""
from pathlib import Path
from dataclasses import replace
from contextlib import nullcontext
import shutil

from .bundle import _elf, _requirements
from .grid_composition_bundle import _PlanInspector, _same
from .grid_shared_launch import CompiledSharedPacking, require_shared_runtime, stage_sources
from .grid_shared_packing import lower
from .runtime import file_hash
from .schedule import Schedule
from .target import Target


def _layout(plan):
    result = dict(grid=list(plan.grid), shared_bytes=plan.shared_bytes, private_stride=plan.private_stride,
                reads=[dict(axes=list(r.axes), iteration=r.iteration, trips=r.trips,
                            grid=list(r.grid), bytes=r.bytes, base=r.base,
                            **({'float_panel_width': r.float_panel_width} if r.float_panel_width else {}))
                       for r in plan.reads])
    if plan.domain_axes:
        result.update(domain_axes=list(plan.domain_axes), domain_bytes=plan.domain_bytes)
    return result


def export_shared_grid(compiled, root):
    from .source_grid import GridArtifact
    shared = compiled._shared
    with nullcontext() if isinstance(compiled, GridArtifact) else compiled._get_pool()._borrow():
        stages = []
        for index, binary in enumerate(shared.binaries):
            artifact = binary.metadata
            suffix = '.ll' if artifact['metadata']['backend'] == 'llvm' else '.c'
            entry = dict(library=f'grid/shared/{index}/kernel.so',
                         source=f'grid/shared/{index}/kernel{suffix}', artifact=artifact)
            for field, original, expected in (
                    ('library', binary.library, artifact['library_sha256']),
                    ('source', binary.library.with_name('kernel' + suffix), artifact['metadata']['source_sha256'])):
                original = Path(original)
                if original.is_symlink() or file_hash(original) != expected:
                    raise ValueError('shared grid artifact changed before export')
                target = root / entry[field]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)
                if file_hash(target) != expected or file_hash(original) != expected:
                    raise ValueError('shared grid artifact changed during export')
            stages.append(entry)
        result = dict(version=3, target=shared.target.to_dict(), layout=_layout(shared.lowering), stages=stages)
        if shared.domain is not None:
            binary = shared.domain
            entry = dict(library='grid/domain/kernel.so', source='grid/domain/kernel.c', artifact=binary.metadata)
            for field, original, digest in (
                    ('library', binary.library, binary.metadata['library_sha256']),
                    ('source', binary.library.with_name('kernel.c'), binary.metadata['metadata']['source_sha256'])):
                if original.is_symlink() or file_hash(original) != digest:
                    raise ValueError('domain artifact changed before export')
                target = root / entry[field]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)
                if file_hash(target) != digest or file_hash(original) != digest:
                    raise ValueError('domain artifact changed during export')
            result.update(version=4, domain=entry)
        if any(r.scalar_index is not None for r in shared.lowering.reads):
            if shared.domain is None:
                raise ValueError('shared scalar preparation requires an owner-local domain')
            result['version'] = 5
        if shared.lowering.coalesced:
            if shared.domain is None:
                raise ValueError('coalesced preparation requires an owner-local domain')
            result['version'] = 6
        if any(r.float_panel_width for r in shared.lowering.reads):
            result['version'] = 7
        from .vector_phases import walk
        if any(ins.attrs.get('mapped_consumer') for ins in walk(shared.lowering.computation.body)):
            result['version'] = 8
        if any(ins.attrs.get('column_banks') for ins in walk(shared.lowering.computation.body)):
            result['version'] = 9
        if any(ins.attrs.get('mapped_epilogue') for ins in walk(shared.lowering.computation.body)):
            result['version'] = 10
        if any(ins.attrs.get('bf16_column_banks') for ins in walk(shared.lowering.computation.body)):
            result['version'] = 11
        if any(ins.attrs.get('bf16_mapped_consumer') for ins in walk(shared.lowering.computation.body)):
            result['version'] = 12
        if any(ins.attrs.get('fp32_map_pipeline') or ins.attrs.get('column_register_extrema')
               for ins in walk(shared.lowering.computation.body)):
            result['version'] = 13
        if shared.lowering.transient_prefix:
            result['version'] = 14
        if shared.lowering.resident_products:
            result.update(base_version=result['version'], version=15)
        if shared.lowering.resident_lifetimes:
            if not shared.lowering.resident_products:
                raise ValueError('shared lifetime requires retained products')
            result['version'] = 16
        if shared.lowering.domain_partition:
            result.update(layout_version=result['version'], version=17,
                          domain_partition=list(shared.lowering.domain_partition))
        if shared.lowering.preparation_guards:
            result.update(guarded_version=result['version'], version=18)
        if shared.lowering.exclusive_storage:
            if result['version'] != 18:
                raise ValueError('exclusive storage requires guarded preparation')
            result['version'] = 19
        if any(r.layout is not None and r.read.dtype != r.value.dtype for r in shared.lowering.reads):
            result.update(converted_version=result['version'], version=20)
        if any(ins.attrs.get('bf16_register_extrema') for ins in walk(shared.lowering.computation.body)):
            result.update(bank_version=result['version'], version=21)
        if _uses_early_columns(shared.lowering):
            result.update(column_version=result['version'], version=22)
        if any(d.path == 'coalesced_matrix_exports' for d in shared.lowering.computation.lowering_decisions):
            result.update(export_version=result['version'], version=23)
        if any(d.path == 'elementwise_map_mask' for d in shared.lowering.computation.lowering_decisions):
            result.update(mask_version=result['version'], version=24)
        if any(d.path == 'transposed_rhs_panel' for d in shared.lowering.computation.lowering_decisions):
            result.update(transpose_version=result['version'], version=25)
        if any(d.path == 'wide_bfloat_columns' for d in shared.lowering.computation.lowering_decisions):
            result.update(wide_column_version=result['version'], version=26)
        return result


def _uses_early_columns(plan):
    return any(d.path == 'early_fp32_columns' for d in plan.computation.lowering_decisions)


def validate_shared_grid(bundle):
    from .resources import compilation_resources, resources_from_metadata
    ordinary = next(iter(bundle.native.manifest['libraries'].values()))['artifact']['metadata']
    stages = bundle._manifest['shared_grid']
    stages = stages.get('stages') if type(stages) is dict else None
    if type(stages) is not list or not stages:
        raise ValueError('invalid shared grid stages')
    try:
        first = stages[0]['artifact']['metadata']
    except (KeyError, TypeError) as exc:
        raise ValueError('invalid shared grid stage metadata') from exc
    if type(first) is not dict:
        raise ValueError('invalid shared grid stage metadata')
    # A previously lowered shared plan can predate binding the ordinary kernel
    # to a pool. Reconstruct it in its original context and check every stage.
    if ('execution_resources' in first and
            not _same(first['execution_resources'], ordinary.get('execution_resources'))):
        raise ValueError('shared grid execution resources differ from the ordinary kernel')
    with compilation_resources(resources_from_metadata(first)):
        from .scale_words import validate_recorded
        from .fp32_stream_policy import validate_column_layout
        from .sve_reference import validate_literal_write
        from functools import partial
        validate = partial(validate_column_layout, _validate_shared_grid_resources)
        return validate_recorded(bundle.kernel, validate_literal_write, validate, bundle)


def _validate_shared_grid_resources(bundle):
    saved = bundle._manifest['shared_grid']
    wide_bfloat = type(saved) is dict and saved.get('version') == 26
    if wide_bfloat:
        previous = saved.get('wide_column_version')
        if type(previous) is not int or not 1 <= previous <= 25 or type(saved['version']) is not int:
            raise ValueError('invalid wide BF16 column layout manifest')
        saved = {k: v for k, v in saved.items() if k != 'wide_column_version'}
        saved['version'] = previous
    transpose_panels = type(saved) is dict and saved.get('version') == 25
    if transpose_panels:
        previous = saved.get('transpose_version')
        if type(saved['version']) is not int or type(previous) is not int or not 1 <= previous <= 24:
            raise ValueError('invalid shared transpose layout manifest')
        saved = {k: v for k, v in saved.items() if k != 'transpose_version'}
        saved['version'] = previous
    elementwise_masks = type(saved) is dict and saved.get('version') == 24
    if elementwise_masks:
        previous = saved.get('mask_version')
        if type(saved['version']) is not int or type(previous) is not int or not 1 <= previous <= 23:
            raise ValueError('invalid shared map mask manifest')
        saved = {k: v for k, v in saved.items() if k != 'mask_version'}
        saved['version'] = previous
    shared_exports = type(saved) is dict and saved.get('version') == 23
    if shared_exports:
        previous = saved.get('export_version')
        if type(saved['version']) is not int or type(previous) is not int or not 1 <= previous <= 22:
            raise ValueError('invalid shared matrix export manifest')
        saved = {k: v for k, v in saved.items() if k != 'export_version'}
        saved['version'] = previous
    early_columns = type(saved) is dict and saved.get('version') == 22
    if early_columns:
        previous = saved.get('column_version')
        if type(saved['version']) is not int or type(previous) is not int or not 3 <= previous <= 21:
            raise ValueError('invalid FP32 column schedule manifest')
        saved = {k: v for k, v in saved.items() if k != 'column_version'}
        saved['version'] = previous
    register_banks = type(saved) is dict and saved.get('version') == 21
    if register_banks:
        previous = saved.get('bank_version')
        if type(saved['version']) is not int or type(previous) is not int or not 11 <= previous <= 20:
            raise ValueError('invalid BF16 register bank manifest')
        saved = {k: v for k, v in saved.items() if k != 'bank_version'}
        saved['version'] = previous
    converted = type(saved) is dict and saved.get('version') == 20
    if converted:
        previous = saved.get('converted_version')
        if type(saved['version']) is not int or type(previous) is not int or not 3 <= previous <= 19:
            raise ValueError('invalid converted shared manifest')
        saved = {k: v for k, v in saved.items() if k != 'converted_version'}
        saved['version'] = previous
    partition = ()
    exclusive = type(saved) is dict and saved.get('version') == 19
    if exclusive:
        saved = {**saved, 'version': 18}

    guarded = type(saved) is dict and saved.get('version') == 18
    if guarded:
        previous = saved.get('guarded_version')
        if type(previous) is not int or not 4 <= previous <= 17:
            raise ValueError('invalid guarded shared manifest')
        saved = {k: v for k, v in saved.items() if k != 'guarded_version'}
        saved['version'] = previous

    if type(saved) is dict and saved.get('version') == 17:
        partition = saved.get('domain_partition')
        previous = saved.get('layout_version')
        if (type(previous) is not int or not 4 <= previous <= 16
                or type(partition) is not list or len(partition) != 2
                or any(type(n) is not int for n in partition)):
            raise ValueError('invalid partitioned shared manifest')
        saved = {k: v for k, v in saved.items() if k not in ('domain_partition', 'layout_version')}
        saved['version'] = previous
    version = saved.get('base_version', saved.get('version')) if type(saved) is dict else None
    if (type(saved) is not dict or type(saved.get('version')) is not int or saved['version'] not in tuple(range(1, 17))
            or type(version) is not int or version not in range(1, 15)
            or (saved['version'] >= 15 and version < 3)
            or set(saved) != ({'version', 'target', 'layout', 'stages'} |
                             ({'base_version'} if saved['version'] >= 15 else set()) |
                             ({'column_exports'} if version == 2 else set()) |
                             ({'domain'} if version >= 4 else set()))
            or type(saved.get('column_exports', False)) is not bool
            or type(saved['layout']) is not dict
            or type(saved['stages']) is not list or not saved['stages']
            or type(saved['target']) is not dict or set(saved['target']) != set(Target('bundle').to_dict())):
        raise ValueError('invalid shared grid manifest')
    target = Target(**saved['target'])
    if not _same(target.to_dict(), saved['target']):
        raise ValueError('noncanonical shared grid target')
    ordinary = next(iter(bundle.native.manifest['libraries'].values()))['artifact']['metadata']
    compiler = _PlanInspector(ordinary['toolchain'])
    schedule = Schedule(**ordinary['schedule'])
    if version == 2:
        schedule = replace(schedule, _column_exports=saved['column_exports'])
    axes = saved['layout'].get('domain_axes', ()) if version >= 4 else ()
    if version >= 4 and (type(axes) is not list or not axes or
            any(type(a) is not int or not 0 <= a < len(bundle.grid) for a in axes) or sorted(set(axes)) != axes):
        raise ValueError('invalid domain axes')
    plan = lower(bundle.kernel, schedule, target, bundle.grid, domain_axes=axes,
                 _scalar_prefixes=version >= 5,
                 _coalesce_preparations=version >= 6,
                 _float_panels=version >= 7,
                 _matrix_streams=version >= 8,
                 _column_banks=version >= 9,
                 _mapped_epilogues=version >= 10,
                 _bf16_column_banks=version >= 11,
                 _bfloat_streams=version == 12,
                 _fp32_stream_policy=version >= 13,
                 _transient_prefix=version >= 14,
                 _resident_products=saved['version'] >= 15,
                 _exclusive_storage=exclusive, _converted_reads=converted,
                 _guarded_bf16_extrema=register_banks, _early_fp32_columns=early_columns,
                 _coalesce_shared_exports=shared_exports, _elementwise_map_masks=elementwise_masks,
                 _transpose_panels=transpose_panels, _wide_bfloat_columns=wide_bfloat)
    if wide_bfloat and (plan is None or not any(
            d.path == 'wide_bfloat_columns' for d in plan.computation.lowering_decisions)):
        raise ValueError('shared BF16 bundle has no wide column export')
    if transpose_panels and (plan is None or not any(
            d.path == 'transposed_rhs_panel' for d in plan.computation.lowering_decisions)):
        raise ValueError('shared grid has no transposed RHS panel')
    if elementwise_masks and (plan is None or not any(
            d.path == 'elementwise_map_mask' for d in plan.computation.lowering_decisions)):
        raise ValueError('shared grid has no elementwise map mask')
    if early_columns and (plan is None or not _uses_early_columns(plan)):
        raise ValueError('shared grid has no early FP32 column schedule')
    if register_banks:
        from .vector_phases import walk
        if plan is None or not any(i.attrs.get('bf16_register_extrema') for i in walk(plan.computation.body)):
            raise ValueError('shared BF16 bundle has no register-carried extrema')
    if converted and (plan is None or not any(r.layout is not None and r.read.dtype != r.value.dtype for r in plan.reads)):
        raise ValueError('converted shared bundle has no converted operand')
    if saved['version'] >= 15 and (plan is None or not plan.resident_products):
        raise ValueError('shared resident bundle has no retained product')
    if saved['version'] == 16:
        from .shared_resident_lifetimes import compose
        plan = compose(plan, target)
        if not plan.resident_lifetimes:
            raise ValueError('shared lifetime bundle has no retained lifetime')
    if version == 14 and (plan is None or not plan.transient_prefix):
        raise ValueError('shared transient bundle has no scratch reuse')
    if version == 13:
        from .vector_phases import walk
        if plan is None or not any(i.attrs.get('fp32_map_pipeline') or i.attrs.get('column_register_extrema')
                                   for i in walk(plan.computation.body)):
            raise ValueError('shared FP32 stream bundle has no selected optimization')
    if version == 12:
        from .vector_phases import walk
        if plan is None or not any(ins.attrs.get('bf16_mapped_consumer') for ins in walk(plan.computation.body)):
            raise ValueError('shared BF16 stream bundle has no mapped consumer')
    if version == 11:
        from .vector_phases import walk
        if plan is None or not any(ins.attrs.get('bf16_column_banks') for ins in walk(plan.computation.body)):
            raise ValueError('shared BF16 column bundle has no banked column export')
    if version == 10:
        from .vector_phases import walk
        if plan is None or not any(ins.attrs.get('mapped_epilogue') for ins in walk(plan.computation.body)):
            raise ValueError('shared export bundle has no mapped matrix epilogue')
    if version == 9:
        from .vector_phases import walk
        if plan is None or not any(ins.attrs.get('column_banks') for ins in walk(plan.computation.body)):
            raise ValueError('shared column bundle has no banked column export')
    if version == 8:
        from .vector_phases import walk
        if plan is None or not any(ins.attrs.get('mapped_consumer') for ins in walk(plan.computation.body)):
            raise ValueError('shared stream bundle has no mapped matrix stream')
    if version == 7 and (plan is None or not any(r.float_panel_width for r in plan.reads)):
        raise ValueError('shared panel bundle has no panel layout')
    if version == 5 and (plan is None or not any(r.scalar_index is not None for r in plan.reads)):
        raise ValueError('shared scalar bundle has no scalar preparation')
    if version == 6 and (plan is None or not plan.coalesced):
        raise ValueError('coalesced bundle has no preparation reuse')
    if partition:
        from .grid_partitioned_owner import partition as apply_partition
        plan = apply_partition(plan, *partition)
    if guarded:
        from .grid_preparation_guards import attach
        plan = attach(plan, bundle.kernel, schedule, target, bundle.grid)
        if plan is None or not plan.preparation_guards:
            raise ValueError('guarded shared bundle has no conditional preparation')
    if exclusive and (plan is None or not plan.exclusive_storage):
        raise ValueError('exclusive shared bundle has no storage reuse')


    if plan is None or not _same(_layout(plan), saved['layout']):
        raise ValueError('shared grid layout differs from reconstructed source plan')
    expected = tuple(stage_sources(plan, compiler, ordinary['backend'], target))
    if len(expected) != len(saved['stages']):
        raise ValueError('shared grid artifact count differs')
    for index, ((spec, source, metadata), entry) in enumerate(zip(expected, saved['stages'])):
        if version == 2:
            # Version 2 kept this choice in the outer shared-grid descriptor.
            metadata['schedule'].pop('_column_exports', None)
        suffix = '.ll' if ordinary['backend'] == 'llvm' else '.c'
        if (type(entry) is not dict or set(entry) != {'library', 'source', 'artifact'}
                or type(entry['artifact']) is not dict
                or entry['library'] != f'grid/shared/{index}/kernel.so'
                or entry['source'] != f'grid/shared/{index}/kernel{suffix}'):
            raise ValueError('shared grid artifact differs from reconstructed source')
        recorded = bundle._path(entry['source']).read_text(encoding='utf-8')
        if source != recorded:
            # Historical predicate cloning numbered SSA temporaries by set
            # iteration order. Accept only a consistent renaming of that
            # reserved identifier family; every other source byte must match.
            from .source_names import equivalent_guard_names
            if not equivalent_guard_names(source, recorded):
                from .native_bfloat import historical_pair_source
                legacy = historical_pair_source(source, ordinary['backend'])
                if legacy == source or not equivalent_guard_names(legacy, recorded):
                    raise ValueError('shared grid source differs from reconstructed source')
                # Compare the complete historical rendering, then verify its
                # original metadata and native binary through the usual path.
            import hashlib
            metadata = {**metadata, 'source_sha256': hashlib.sha256(recorded.encode()).hexdigest()}
            source = recorded
        if not _same(entry['artifact'].get('metadata'), metadata):
            raise ValueError('shared grid artifact differs from reconstructed source')
        _requirements(metadata, staged=True)
        if (file_hash(bundle._path(entry['library'])) != entry['artifact'].get('library_sha256')
                or file_hash(bundle._path(entry['source'])) != metadata['source_sha256']
                or bundle._path(entry['source']).read_text(encoding='utf-8') != source):
            raise ValueError('shared grid binary or source identity mismatch')
        if _elf(bundle._path(entry['library'])) != bundle.native.manifest['platform']:
            raise ValueError('shared grid platform mismatch')
    if version >= 4:
        from .grid_shared_domain import source as domain_source, metadata as domain_metadata
        entry = saved['domain']
        metadata = domain_metadata(plan, compiler)
        if (type(entry) is not dict or set(entry) != {'library', 'source', 'artifact'} or
                entry['library'] != 'grid/domain/kernel.so' or entry['source'] != 'grid/domain/kernel.c' or
                type(entry['artifact']) is not dict or not _same(entry['artifact'].get('metadata'), metadata)):
            raise ValueError('domain adapter differs from reconstructed plan')
        if (file_hash(bundle._path(entry['library'])) != entry['artifact'].get('library_sha256') or
                file_hash(bundle._path(entry['source'])) != metadata['source_sha256'] or
                bundle._path(entry['source']).read_text(encoding='utf-8') != domain_source(plan) or
                _elf(bundle._path(entry['library'])) != bundle.native.manifest['platform']):
            raise ValueError('domain adapter identity mismatch')
    return plan, tuple(spec for spec, _, _ in expected)


def load_shared_grid(bundle, pool):
    from .shared_launch import _StageBinary
    with pool._borrow():
        require_shared_runtime(pool)
        binaries = []
        for spec, entry in zip(bundle._shared_specs, bundle._manifest['shared_grid']['stages']):
            binary = _StageBinary(spec, bundle._path(entry['library']), entry['artifact'])
            binary._check_target(pool.target)
            binaries.append(binary)
        domain = None
        if bundle._shared_plan.domain_axes:
            from .grid_shared_domain import DomainBinary
            entry = bundle._manifest['shared_grid']['domain']
            domain = DomainBinary(bundle._path(entry['library']), entry['artifact'])
    return CompiledSharedPacking(bundle._shared_plan, tuple(binaries),
                                 Target(**bundle._manifest['shared_grid']['target']), domain)
