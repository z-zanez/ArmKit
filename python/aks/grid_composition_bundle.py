"""Compiler-free deployment of automatically composed source-grid programs."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from .bundle import OperatorBundle, _json, export_bundle
from .composition import plan_composition
from .grid_composition import GridComposition
from .ir import Kernel
from .runtime import Compiler, file_hash
from .target import Target


class _PlanInspector:
    """Pure lowering/emission only: no toolchain discovery, cache or subprocess."""
    inspect = Compiler.inspect
    inspect_group = Compiler.inspect_group
    _source = Compiler._source
    _source_metadata = Compiler._source_metadata
    _validate_arm_toolchain = Compiler._validate_arm_toolchain

    def __init__(self, identity): self.identity = identity


def _wire(stage):
    return dict(inputs=[list(pair) for pair in stage.inputs], outputs=list(stage.outputs))


def _same(left, right):
    # JSON comparison distinguishes booleans from integers in recorded indices.
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def export_composition(executable, root):
    from .source_artifact import CompositionArtifact
    if type(executable) not in (GridComposition, CompositionArtifact):
        raise TypeError('grid composition export requires a compiler-created composition')
    plan = executable.plan
    if (executable.tuning_configuration is not None and
            executable.tuning_configuration.partition._reuse_scratch != plan._reuse_scratch):
        raise ValueError('grid tuning scratch choice differs from plan')
    if len(plan.stages) != len(executable.children) or not plan.stages:
        raise ValueError('grid composition stage count differs')
    root.mkdir()
    stages, platforms = [], []
    for index, (stage, child) in enumerate(zip(plan.stages, executable.children)):
        if child.kernel.digest != stage.kernel.digest:
            raise ValueError('grid composition child differs from plan')
        name = f'operators/{index}/manifest.json'
        export_bundle(child, (root/name).parent)
        operator = OperatorBundle((root/name).parent)
        stages.append(dict(**_wire(stage), artifact=dict(file=name, sha256=file_hash(root/name))))
        platforms.append(operator.manifest['platform'])
    if any(platform != platforms[0] for platform in platforms):
        raise ValueError('grid composition platforms differ')
    data = dict(format='aks-grid-composition', version=1, kind='composition',
        kernel=plan.kernel.to_dict(), backend=plan.backend, target=plan.target.to_dict(),
        stages=stages, dependencies=[list(pair) for pair in plan.dependencies],
        workspace_bytes=plan.workspace_bytes, estimate=plan.estimate.to_dict(), platform=platforms[0])
    if executable.tuning_configuration is not None:
        data.update(version=2, tuning_configuration=executable.tuning_configuration.to_dict())
    if plan._reuse_scratch:
        data.update(version=3, scratch_layout=plan.scratch_layout,
                    tuning_configuration=(None if executable.tuning_configuration is None
                                          else executable.tuning_configuration.to_dict()))
    legacy = replace(plan, _compact_storage=False)
    if (plan._compact_storage and
            (plan.intermediate_layout != legacy.intermediate_layout or plan.scratch_layout != legacy.scratch_layout)):
        data.update(version=4, storage_placement='interference-compaction',
                    intermediate_layout=plan.intermediate_layout, scratch_layout=plan.scratch_layout,
                    reuse_scratch=plan._reuse_scratch,
                    tuning_configuration=(None if executable.tuning_configuration is None
                                          else executable.tuning_configuration.to_dict()))
    if executable._preparation is not None:
        from .grid_preparation_bundle import export_grid_preparation
        data.pop('storage_placement', None)
        data.update(version=5, compact_storage=plan._compact_storage,
            intermediate_layout=plan.intermediate_layout, scratch_layout=plan.scratch_layout,
            reuse_scratch=plan._reuse_scratch, workspace_bytes=executable.workspace_bytes,
            tuning_configuration=(None if executable.tuning_configuration is None
                                  else executable.tuning_configuration.to_dict()),
            shared_preparation=export_grid_preparation(executable._preparation, root))
    (root/'composition.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    GridCompositionBundle(root)


class GridCompositionBundle:
    """Reconstruct the automatic partition before trusting its wiring or storage.

    Version 1 pins automatic planning; version 2 retains explicit measured
    schedule/partition choices and reconstructs them with the same planner.
    Version 3 additionally reconstructs dependency-proven scratch reuse.
    Version 4 records compact placement; older versions retain their allocator. A
    planner change that cannot reproduce a stored plan fails rather than
    executing its original source ownership proof against unrelated stages.
    Native libraries must still be trusted; hashes are not code signatures.
    """
    _path = OperatorBundle._path
    manifest = OperatorBundle.manifest

    def __init__(self, directory):
        self.directory = Path(directory).absolute()
        if self.directory.is_symlink(): raise ValueError('composition root cannot be a symlink')
        self._manifest = _json(self._path('composition.json'))
        self._validate()

    def _validate(self):
        data = self._manifest
        fields = {'format', 'version', 'kind', 'kernel', 'backend', 'target', 'stages',
                  'dependencies', 'workspace_bytes', 'estimate', 'platform'}
        if type(data) is dict and data.get('version') in (2, 3, 4, 5): fields.add('tuning_configuration')
        if type(data) is dict and data.get('version') in (3, 4, 5): fields.add('scratch_layout')
        if type(data) is dict and data.get('version') == 4:
            fields.update(('storage_placement', 'intermediate_layout', 'reuse_scratch'))
        if type(data) is dict and data.get('version') == 5:
            fields.update(('compact_storage', 'intermediate_layout', 'reuse_scratch', 'shared_preparation'))
        if (type(data) is not dict or set(data) != fields or data['format'] != 'aks-grid-composition'
                or type(data['version']) is not int or data['version'] not in (1, 2, 3, 4, 5) or data['kind'] != 'composition'
                or data['backend'] not in ('c', 'llvm') or type(data['stages']) is not list or not data['stages']
                or type(data['target']) is not dict or set(data['target']) != set(Target('bundle').to_dict())):
            raise ValueError('invalid grid composition manifest')
        if data['version'] == 4 and (data['storage_placement'] != 'interference-compaction'
                                     or type(data['reuse_scratch']) is not bool):
            raise ValueError('invalid grid composition storage placement')
        if data['version'] == 5 and (type(data['compact_storage']) is not bool or type(data['reuse_scratch']) is not bool):
            raise ValueError('invalid grid preparation storage placement')
        reuse_scratch = data['version'] == 3 or (data['version'] in (4, 5) and data['reuse_scratch'])
        target = Target(**data['target'])
        if not _same(target.to_dict(), data['target']): raise ValueError('noncanonical composition target')
        kernel = Kernel.from_json(json.dumps(data['kernel']))
        if not kernel.is_concrete or not _same(kernel.to_dict(), data['kernel']):
            raise ValueError('invalid grid composition kernel')
        operators, metadata = [], []
        for index, record in enumerate(data['stages']):
            if type(record) is not dict or set(record) != {'inputs', 'outputs', 'artifact'}:
                raise ValueError('invalid grid composition stage')
            artifact = record['artifact']
            name = f'operators/{index}/manifest.json'
            if (type(artifact) is not dict or set(artifact) != {'file', 'sha256'} or artifact['file'] != name
                    or file_hash(self._path(name)) != artifact['sha256']):
                raise ValueError('grid composition stage artifact hash mismatch')
            operator = OperatorBundle(self._path(name).parent)
            manifest = operator.manifest
            if manifest['kind'] != 'serial' or manifest['platform'] != data['platform']:
                raise ValueError('grid composition requires compatible serial stages')
            if len(manifest['libraries']) != 1:
                raise ValueError('grid composition stage requires one library')
            native = next(iter(manifest['libraries'].values()))['artifact']['metadata']
            if native['backend'] != data['backend']:
                raise ValueError('grid composition backend differs from stage')
            metadata.append(native)
            operators.append(operator)
        if any(not _same(m['toolchain'], metadata[0]['toolchain']) for m in metadata):
            raise ValueError('grid composition toolchain identities differ')
        from .resources import resources_from_metadata
        resources = resources_from_metadata(metadata[0])
        if any(resources_from_metadata(m) != resources for m in metadata):
            raise ValueError('grid composition lowering resources differ')
        configuration = None
        if data['version'] == 2 or (data['version'] in (3, 4, 5) and data['tuning_configuration'] is not None):
            from .tuning import TuningConfig
            configuration = TuningConfig.from_dict(data['tuning_configuration'])
            if (configuration.partition is None or configuration.backend != data['backend'] or
                    configuration.schedule.threads != 1 or configuration.partition.vector_schedule.threads != 1 or
                    (configuration.partition.reuse_preparations != (data['version'] == 5)) or
                    not _same(configuration.to_dict(), data['tuning_configuration'])):
                raise ValueError('invalid grid tuning configuration')
            if configuration.partition._reuse_scratch != reuse_scratch:
                raise ValueError('grid tuning scratch choice differs from manifest version')
        from .scale_words import validate_recorded
        return validate_recorded(kernel, self._validate_plan, data, kernel, target, reuse_scratch,
                                 operators, metadata, resources, configuration)

    def _validate_plan(self, data, kernel, target, reuse_scratch, operators, metadata, resources, configuration):
        from .resources import compilation_resources
        from .tuning import _composition_plan
        inspector = _PlanInspector(metadata[0]['toolchain'])
        # Restore every compiler-owned choice through the same path as tuning.
        with compilation_resources(resources):
            plan = (plan_composition(kernel, compiler=inspector, target=target,
                                     backend=data['backend'], workers=1,
                                     _recorded_tiles=tuple(tuple(m['schedule']['tile']) for m in metadata))
                    if configuration is None else _composition_plan(configuration, inspector,
                        kernel, target, SimpleNamespace(cpus=(0,))))
        plan = replace(plan, _reuse_scratch=reuse_scratch, _compact_storage=(
            data['compact_storage'] if data['version'] == 5 else data['version'] == 4))
        if data['version'] in (3, 4, 5):
            if not _same(plan.scratch_layout, data['scratch_layout']):
                raise ValueError('grid composition scratch differs from dependency-proven layout')
        if data['version'] in (4, 5) and not _same(plan.intermediate_layout, data['intermediate_layout']):
            raise ValueError('grid composition intermediates differ from dependency-proven layout')
        self._preparation_plan = None
        if data['version'] == 5:
            from .grid_preparation_bundle import validate_grid_preparation
            with compilation_resources(resources):
                self._preparation_plan, self._preparation_specs = validate_grid_preparation(self, plan, inspector)
            if configuration is not None and configuration.partition._bounded_preparation != json.loads(
                    self._preparation_plan.bindings)['bounded_lookahead']:
                raise ValueError('grid preparation window differs from tuning configuration')
        workspace_bytes = plan.workspace_bytes if self._preparation_plan is None else self._preparation_plan.workspace_bytes
        if (len(plan.stages) != len(operators) or not _same(plan.kernel.to_dict(), data['kernel'])
                or not _same(plan.dependencies, data['dependencies'])
                or not _same(workspace_bytes, data['workspace_bytes'])
                or not _same(plan.estimate.to_dict(), data['estimate'])):
            raise ValueError('grid composition plan differs from reconstructed source plan')
        for stage, record, operator, native, estimate in zip(plan.stages, data['stages'], operators,
                                                             metadata, plan.estimate.members):
            if (not _same(_wire(stage), {key: record[key] for key in ('inputs', 'outputs')})
                    or stage.kernel.digest != operator.kernel.digest
                    or not _same(stage.schedule.to_dict(), native['schedule'])
                    or native['workspace_bytes'] != estimate.workspace_bytes
                    or native['source_sha256'] not in estimate.source_hashes):
                raise ValueError('grid composition stage wiring or lowering differs from source plan')
        self.plan, self.kernel, self._operators = plan, plan.kernel, tuple(operators)
        self.tuning_configuration = configuration

    def load(self, *, pool=None):
        if pool is not None: raise ValueError('grid stage loading does not use a pool')
        self._validate()
        preparation = None
        if self._preparation_plan is not None:
            from .grid_preparation_bundle import load_grid_preparation
            preparation = load_grid_preparation(self)
        return GridComposition(self.plan, tuple(operator.load() for operator in self._operators),
                               self.tuning_configuration, preparation)

    @property
    def stage_count(self):
        return len(self.plan.stages) if self._preparation_plan is None else len(self._preparation_plan.tasks)
