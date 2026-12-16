"""Exact whole-grid execution identities for search-local candidate pruning."""

import json
import math

from .tuning_equivalence import configuration_contract, execution_identity


def grid_execution_identity(config, compiled, binaries, *, entry=None):
    from .composition import CompositionPlan
    from .framework_tuning import FrameworkEntry
    from .grid_composition import GridComposition
    from .grid_tensor_plan import grid_template
    from .jit import CompiledFunction
    from .runtime import Executable
    from .source_grid import CompiledGrid
    from .tuning import TuningConfig

    if type(compiled) is not CompiledGrid or type(compiled.core) is not CompiledFunction:
        return None
    if entry is not None and (type(entry) is not FrameworkEntry or entry.grid != compiled.grid):
        return None
    executable = compiled.core.executable
    preparation = None
    if config.partition is None:
        if type(executable) is not Executable:
            return None
        children = (executable,)
        configs = (config,)
    else:
        if (type(executable) is not GridComposition or type(executable.plan) is not CompositionPlan
                or any(type(child) is not Executable for child in executable.children)):
            return None
        children = executable.children
        configs = tuple(TuningConfig(stage.schedule, executable.plan.backend) for stage in executable.plan.stages)
        if len(children) != len(configs):
            return None
        preparation = executable._preparation
        if preparation is not None:
            from .grid_preparation import CompiledGridPreparation
            if type(preparation) is not CompiledGridPreparation: return None
            children = executable.execution_children
            configs = tuple(TuningConfig(executable.plan.stages[t.stage].schedule, executable.plan.backend)
                            for t in preparation.plan.tasks)
    stages = []
    for c, child in zip(configs, children):
        from .shared_launch import _StageBinary
        if type(child) is _StageBinary:
            from .tuning_equivalence import _DESCRIPTIVE_FIELDS
            hashes = {item['path']: item['sha256'] for item in binaries}
            metadata = child.metadata['metadata']
            stages.append(dict(version=1, kind='serial', configuration=configuration_contract(c.to_dict()),
                workspace_bytes=child.workspace_bytes, libraries=[dict(sha256=hashes[str(child.library)],
                    contract={k: v for k, v in metadata.items() if k not in _DESCRIPTIVE_FIELDS})]))
        else:
            stages.append(execution_identity(c, child, binaries))
    if any(stage is None for stage in stages):
        return None
    wiring = grid_template(compiled)
    # Addresses and owners differ between equivalent loaded artifacts. The
    # actual ordered libraries and fixed wiring prove their replacement.
    for key in ('owner', 'pool', 'run'):
        wiring.pop(key)
    for task in wiring['tasks']:
        task.pop('function')
    result = dict(version=1, kind='grid', configuration=configuration_contract(config.to_dict()),
        grid=list(compiled.grid), workers=compiled._workers, workspace_bytes=compiled.workspace_bytes,
        compact=hasattr(compiled.function.pool._handle, 'aks_grid_create'),
        stages=stages, wiring=wiring,
        libraries=[library for stage in stages for library in stage['libraries']], entry=None)
    if preparation is not None:
        from dataclasses import asdict
        result.update(version=2, preparation=dict(bindings=json.loads(preparation.plan.bindings),
            plan=preparation.plan.preflight.to_dict(), tasks=[asdict(t) for t in preparation.plan.tasks]))
    if entry is not None:
        result['entry'] = dict(version=1, kind='framework', framework=entry.metadata,
                               arguments=entry.schema, returns=entry.structure)
    return json.loads(json.dumps(result, allow_nan=False))


def validate_grid_equivalence(report, budgets, order, allowed):
    """Keep older reports valid, but require full evidence for every skipped row."""
    request, rows = report['request'], report['candidates']
    scope = request['context']
    workspace_policy = scope.get('grid_workspace_policy', 'per-program')
    if workspace_policy not in ('per-program', 'active-slots'):
        raise ValueError('invalid grid workspace policy')
    position = {index: i for i, index in enumerate(order)}
    for row in rows:
        duplicate = row['status'] == 'binary-equivalent'
        identity = row.get('execution_identity')
        if not duplicate and 'equivalent_to' in row:
            raise ValueError('unexpected grid equivalence reference')
        if identity is None:
            if duplicate: raise ValueError('missing grid equivalence evidence')
            continue
        if (row['status'] not in ('measured', 'binary-equivalent') or row['index'] not in allowed
                or identity.get('version') != (2 if row['configuration'].get('partition', {}).get('reuse_preparations') else 1)
                or identity.get('kind') != 'grid'
                or identity.get('configuration') != configuration_contract(row['configuration'])
                or identity.get('grid') != scope['grid']
                or type(identity.get('workers')) is not int or identity['workers'] != budgets[row['index']]
                or identity.get('workspace_bytes') != row.get('workspace_bytes')
                or type(identity.get('compact')) is not bool):
            raise ValueError('invalid grid execution contract')
        expected_entry = None
        if 'framework_entry' in scope:
            if scope['framework_entry'].get('framework') not in ('cpu-pytorch', 'cpu-dlpack'):
                raise ValueError('unknown grid equivalence framework')
            expected_entry = dict(version=1, kind='framework', framework=scope['framework_entry'],
                                  arguments=scope['arguments'], returns=scope['returns'])
        if identity.get('entry') != expected_entry:
            raise ValueError('grid equivalence framework contract differs')
        wiring, stages = identity['wiring'], identity['stages']
        if (not stages or wiring['grid'] is not True or wiring['grid_shape'] != scope['grid']
                or wiring['workspace'] != row['workspace_bytes'] or len(wiring['tasks']) != len(stages)
                or len(wiring['parents']) != len(stages)
                or not {'inputs', 'outputs', 'temporaries', 'constants', 'copies', 'program_stride', 'policy'} <= wiring.keys()
                or {'owner', 'pool', 'run'} & wiring.keys()
                or any('function' in task for task in wiring['tasks'])):
            raise ValueError('invalid grid wiring contract')
        if 'partition' not in row['configuration'] and len(stages) != 1:
            raise ValueError('ordinary grid has multiple stages')
        if identity['version'] == 2:
            prepared = identity.get('preparation')
            if (type(prepared) is not dict or set(prepared) != {'bindings', 'plan', 'tasks'}
                    or len(prepared['tasks']) != len(stages)
                    or prepared['plan']['workspace_bytes'] > wiring['program_stride']):
                raise ValueError('invalid grid preparation execution contract')
            for index, (task, actual) in enumerate(zip(prepared['tasks'], wiring['tasks'])):
                parents = [e['source'] for e in prepared['plan']['layout']['dependencies']['edges'] if e['target'] == index]
                if (task['workspace_offset'] != actual['workspace']
                        or task['workspace_bytes'] != actual['workspace_bytes']
                        or parents != wiring['parents'][index]):
                    raise ValueError('grid preparation wiring differs from execution contract')
        elif 'preparation' in identity:
            raise ValueError('unexpected grid preparation execution contract')
        slots = math.prod(scope['grid'])
        if workspace_policy == 'active-slots': slots = min(slots, budgets[row['index']])
        if (type(wiring['program_stride']) is not int or wiring['program_stride'] < 0
                or wiring['program_stride'] % 64 or wiring['program_stride'] * slots != row['workspace_bytes']):
            raise ValueError('invalid grid workspace stride')
        if 'partition' not in row['configuration'] and stages[0]['configuration'] != identity['configuration']:
            raise ValueError('ordinary grid child configuration differs')
        libraries = []
        for stage, task in zip(stages, wiring['tasks']):
            if stage.get('kind') != 'serial' or stage.get('version') != 1 or len(stage.get('libraries', [])) != 1:
                raise ValueError('invalid grid child contract')
            if (task['workspace_bytes'] != stage['workspace_bytes']
                    or not {'inputs', 'destinations', 'workspace', 'output_strides', 'target', 'assertions'} <= task.keys()):
                raise ValueError('invalid grid task contract')
            libraries.extend(stage['libraries'])
        if (libraries != identity['libraries']
                or {r['sha256'] for r in libraries} != {r['sha256'] for r in row.get('binaries', [])}):
            raise ValueError('grid binary evidence differs from stages')
        if not duplicate:
            continue
        target = row.get('equivalent_to')
        if (type(target) is not int or not 0 <= target < len(rows)
                or rows[target]['status'] != 'measured' or position[target] >= position[row['index']]
                or identity != rows[target].get('execution_identity')
                or row['samples_ns'] or 'median_ns' in row or 'p95_ns' in row):
            raise ValueError('grid equivalence lacks a preceding measured representative')
