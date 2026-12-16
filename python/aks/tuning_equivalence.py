"""Omit repeated timing only for identical code and prepared execution contracts."""

import json


# These fields affect emitted code, not ordinary-call or task binding behavior.
_CODEGEN_FIELDS = ('tile', 'vector_loop', 'selection_block', 'reduction_unroll',
                   'load_ahead', 'za_export_rows', 'pair_scale_groups')
_DESCRIPTIVE_FIELDS = {'schedule', 'source_sha256', 'workspace_plan', 'region_plan'}


def configuration_contract(configuration):
    result = json.loads(json.dumps(configuration))
    schedules = [result['schedule']]
    if 'partition' in result:
        schedules.append(result['partition']['vector_schedule'])
    for schedule in schedules:
        for name in _CODEGEN_FIELDS:
            schedule.pop(name, None)
    return result


def supports_entry(entry):
    if entry is None:
        return True
    from .framework_tuning import FrameworkEntry
    return type(entry) is FrameworkEntry and not entry.grid


def execution_identity(config, executable, binaries, *, entry=None):
    if not supports_entry(entry):
        return None
    identity = (_composition_identity(config, executable, binaries) if config.partition is not None
                else _ordinary_identity(config, executable, binaries))
    if identity is not None and entry is not None:
        identity['entry'] = json.loads(json.dumps(dict(version=1, kind='framework',
            framework=entry.metadata, arguments=entry.schema, returns=entry.structure), allow_nan=False))
    return identity


def _ordinary_identity(config, executable, binaries):
    from .parallel import ParallelExecutable
    from .runtime import Executable

    if type(executable) not in (Executable, ParallelExecutable):
        return None
    hashes = {item['path']: item['sha256'] for item in binaries}

    def library(child):
        metadata = child.metadata['metadata']
        return dict(sha256=hashes[str(child.library)],
                    contract={k: v for k, v in metadata.items() if k not in _DESCRIPTIVE_FIELDS})

    result = dict(version=1, configuration=configuration_contract(config.to_dict()),
                  workspace_bytes=executable.workspace_bytes)
    if type(executable) is Executable:
        result.update(kind='serial', libraries=[library(executable)])
    else:
        shared = executable._shared
        result.update(kind='parallel', plan=executable.plan.to_dict(),
            workspace_offsets=list(executable.workspace_offsets),
            preparation_plan=None if shared is None else shared[0].plan.to_dict(),
            producers=0 if shared is None else len(shared[1]),
            libraries=[library(child) for child in executable.artifact_children])
    return json.loads(json.dumps(result, allow_nan=False))


def _composition_identity(config, executable, binaries):
    from .composition import CompiledComposition, CompositionPlan
    from .composition_preparation import _CompiledPreparation
    from .group import GroupedExecutable
    from .shared_launch import _StageBinary
    from .tuning import TuningConfig

    if (type(executable) is not CompiledComposition or type(executable.plan) is not CompositionPlan
            or type(executable.executable) is not GroupedExecutable):
        return None
    plan, group = executable.plan, executable.executable
    if len(plan.stages) != len(group.children):
        return None
    children = []
    for stage, child in zip(plan.stages, group.children):
        identity = execution_identity(TuningConfig(stage.schedule, plan.backend), child, binaries)
        if identity is None:
            return None
        children.append(identity)
    preparation = None
    extra = []
    if executable._preparation is not None:
        prepared = executable._preparation
        if type(prepared) is not _CompiledPreparation or prepared.plan is not plan:
            return None
        hashes = {item['path']: item['sha256'] for item in binaries}
        stages = []
        for node, task, binary in prepared.stages:
            if type(binary) is not _StageBinary:
                return None
            record = dict(sha256=hashes[str(binary.library)], contract={k:v
                for k,v in binary.metadata['metadata'].items() if k not in _DESCRIPTIVE_FIELDS})
            extra.append(record)
            stages.append(dict(node=node, task=task, library=record))
        preparation = dict(preflight=prepared.preflight.to_dict(), stages=stages)
    libraries = [library for child in children for library in child['libraries']] + extra
    result = dict(version=2, kind='composition', configuration=configuration_contract(config.to_dict()),
        workspace_bytes=executable.workspace_bytes, libraries=libraries,
        kernel=plan.kernel.to_dict(include_sources=False), target=plan.target.to_dict(),
        workers=group.estimate.workers, dependencies=plan.dependencies,
        output_ids=plan.output_ids, intermediate_ids=plan.intermediate_ids,
        intermediate_layout=plan.intermediate_layout, column_major=plan.column_major,
        scratch_layout=plan.scratch_layout,
        stages=[dict(inputs=s.inputs, outputs=s.outputs, execution=child)
                for s,child in zip(plan.stages, children)], preparation=preparation)
    return json.loads(json.dumps(result, allow_nan=False))


def _validate_composition_identity(identity, configuration):
    required = {'kernel', 'target', 'workers', 'dependencies', 'output_ids', 'intermediate_ids',
                'intermediate_layout', 'column_major', 'scratch_layout', 'stages', 'preparation'}
    if (identity.get('version') != 2 or identity.get('kind') != 'composition'
            or not required <= identity.keys() or type(identity['workers']) is not int
            or identity['workers'] < 1 or not identity['stages']):
        raise ValueError('invalid composition execution contract')
    libraries = []
    for stage in identity['stages']:
        if not {'inputs', 'outputs', 'execution'} <= stage.keys():
            raise ValueError('missing composition stage wiring')
        child = stage['execution']
        if child.get('version') != 1 or child.get('kind') not in ('serial', 'parallel'):
            raise ValueError('invalid composition child contract')
        if not child.get('libraries'):
            raise ValueError('missing composition child libraries')
        libraries.extend(child['libraries'])
    preparation = identity['preparation']
    if configuration['partition'].get('reuse_preparations', False) != (preparation is not None):
        raise ValueError('composition preparation contract differs')
    if preparation is not None:
        if not {'preflight', 'stages'} <= preparation.keys() or not preparation['stages']:
            raise ValueError('invalid composition preparation contract')
        libraries.extend(stage['library'] for stage in preparation['stages'])
    if libraries != identity['libraries']:
        raise ValueError('composition libraries differ from ordered stages')


def validate_equivalence(report):
    from .tuning_order import prepare_search_order

    rows = report['candidates']
    ref = report.get('selection_policy', {}).get('reference_index')
    order, _ = prepare_search_order(report.get('search_order'), len(rows), report['max_candidates'], ref)
    position = {index: i for i, index in enumerate(order)}
    for row in rows:
        duplicate = row['status'] == 'binary-equivalent'
        identity = row.get('execution_identity')
        if not duplicate and 'equivalent_to' in row:
            raise ValueError('unexpected binary equivalence reference')
        if identity is None:
            if duplicate: raise ValueError('missing binary equivalence evidence')
            continue
        entry = identity.get('entry')
        source = report.get('context', {}).get('environment', {}).get('aks_source_function', {})
        framework = source.get('framework_entry')
        if entry is not None or framework is not None:
            expected = dict(version=1, kind='framework', framework=framework,
                            arguments=source.get('arguments'), returns=source.get('returns'))
            if (framework is None or framework.get('framework') not in ('cpu-pytorch', 'cpu-dlpack')
                    or entry != expected):
                raise ValueError('binary equivalence framework entry differs from tuning context')
        composition = 'partition' in row['configuration']
        if (row['status'] not in ('measured', 'binary-equivalent')
                or identity.get('version') != (2 if composition else 1)
                or identity.get('configuration') != configuration_contract(row['configuration'])
                or identity.get('workspace_bytes') != row.get('workspace_bytes')):
            raise ValueError('invalid binary execution contract')
        kind = 'composition' if composition else ('serial' if row['configuration']['schedule']['threads'] == 1 else 'parallel')
        libraries = identity.get('libraries', [])
        if (identity.get('kind') != kind or not libraries
                or {r['sha256'] for r in libraries} != {r['sha256'] for r in row.get('binaries', [])}
                or (kind == 'serial' and len(libraries) != 1)
                or (kind == 'parallel' and not {'plan', 'workspace_offsets', 'preparation_plan', 'producers'} <= identity.keys())):
            raise ValueError('invalid binary library evidence')
        if composition:
            _validate_composition_identity(identity, row['configuration'])
        if not duplicate:
            continue
        target = row.get('equivalent_to')
        if (type(target) is not int or not 0 <= target < len(rows)
                or rows[target]['status'] != 'measured'
                or position[target] >= position[row['index']]
                or identity != rows[target].get('execution_identity')
                or row['samples_ns'] or 'median_ns' in row or 'p95_ns' in row):
            raise ValueError('binary equivalence does not match a measured representative')
