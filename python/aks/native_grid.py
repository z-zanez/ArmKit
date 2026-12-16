"""Address-independent source-grid plans for standalone native deployment.

This module inspects existing artifacts; it never loads kernels, starts a pool,
traces source, or enumerates logical programs. Live Tensor dispatch uses the
same template builders. The standalone C++ executor consumes this plan in a
subsequent integration step; this is not a replacement executable API.
"""
from dataclasses import dataclass
import math

from .function_bundle import FunctionBundle
from .grid_tensor_plan import grid_template_plan, preparation_contract
from .grid_shared_tensor import shared_template_plan
from .native_deployment import CAPABILITIES
from .runtime import file_hash


@dataclass(frozen=True)
class _Stage:
    kernel: object
    metadata: dict
    index: int

    @property
    def workspace_bytes(self): return self.metadata['metadata']['workspace_bytes']


def grid_deployment_spec(bundle):
    """Retain the complete checked grid, including preparations and domains."""
    if not isinstance(bundle, FunctionBundle): bundle = FunctionBundle(bundle)
    bundle._validate()
    data = bundle.manifest
    if data['kind'] != 'grid': raise ValueError('native grid requires a source-grid bundle')
    files, libraries = {}, []

    def remember(path, digest):
        if path in files and files[path] != digest:
            raise ValueError('inconsistent grid artifact identity')
        if file_hash(bundle._path(path)) != digest:
            raise ValueError('grid artifact changed during native inspection')
        files[path] = digest

    def manifest(path): remember(path, file_hash(bundle._path(path)))

    def stage(kernel, entry, prefix=''):
        artifact = entry['artifact']
        library = prefix + entry['library']
        remember(library, artifact['library_sha256'])
        if 'source' in entry:
            remember(prefix + entry['source'], artifact['metadata']['source_sha256'])
        # Repeated preparation tasks may use the same binary. Keep one
        # immutable library record and reference it from their stage templates.
        record = dict(path=library, artifact=artifact)
        if record not in libraries: libraries.append(record)
        return _Stage(kernel, artifact, libraries.index(record))

    def operator(value):
        prefix = value.directory.relative_to(bundle.directory).as_posix()
        prefix = '' if prefix == '.' else prefix + '/'
        manifest(prefix + 'manifest.json')
        native = value.manifest
        for path, digest in native['files'].items(): remember(prefix + path, digest)
        if native['kind'] != 'serial' or len(native['libraries']) != 1:
            raise ValueError('grid templates require serial numerical artifacts')
        return stage(value.kernel, next(iter(native['libraries'].values())), prefix)

    manifest('function.json')
    manifest(data['artifact']['file'])
    runtime = data['grid']['pool']
    workers = runtime['workers'] if runtime is not None else (
        data['grid'].get('host_workers', 0) if math.prod(bundle.grid) else 0)
    if runtime is not None:
        for path, digest in runtime['files'].items(): remember(path, digest)
    count = math.prod(bundle.grid)
    slots = min(count, workers)
    plan = preparation = None
    domain_index = None
    if data['version'] == 7:
        # The ordinary core remains part of the verified source bundle, but
        # only shared preparation/compute libraries belong to its runtime plan.
        operator(bundle.native)
        libraries.clear()
        saved = data['shared_grid']
        children = tuple(stage(spec.program.kernel, entry)
                         for spec, entry in zip(bundle._shared_specs, saved['stages']))
        plan = bundle._shared_plan
        template = shared_template_plan(bundle.kernel, bundle.grid, plan, children,
            workers=workers, workspace_bytes=plan.resources(workers)['workspace_bytes'])
        for group in template['shared_domains']:
            for task in group['stages']:
                task['library'] = children[task.pop('stage')].index
        if plan.domain_axes:
            domain_index = stage(None, saved['domain']).index
    else:
        if data['version'] == 4:
            plan = bundle.native.plan
            original = tuple(operator(value) for value in bundle.native._operators)
            preparation = bundle.native._preparation_plan
            children = original
            if preparation is not None:
                saved = bundle.native.manifest['shared_preparation']
                replacements = {node: stage(spec.program.kernel, entry)
                    for (node, spec), entry in zip(bundle.native._preparation_specs, saved['stages'])}
                children = tuple(replacements.get(task.node, original[task.stage])
                                 for task in preparation.tasks)
            program_bytes = bundle.native.manifest['workspace_bytes']
        else:
            children = (operator(bundle.native),)
            program_bytes = bundle.native.manifest['workspace_bytes']
        template = grid_template_plan(bundle.kernel, bundle.grid, children,
            workspace_bytes=((program_bytes + 63)//64*64) * slots,
            program_bytes=program_bytes, plan=plan, preparation=preparation)
        template['workspace_slots'] = slots
        for task in template['tasks']:
            task['library'] = children[task.pop('stage')].index
        if preparation is not None:
            template['preparation_bindings'] = preparation_contract(preparation)
    caps, widths = [0, 0], dict(sve_bytes=0, sme_bytes=0)
    for entry in libraries:
        target = entry['artifact']['metadata'].get('target') or {}
        for feature in target.get('features', ()):
            if feature not in CAPABILITIES: raise ValueError('unsupported grid capability: ' + feature)
            word, bit = CAPABILITIES[feature]
            caps[word] |= 1 << bit
        for field in widths:
            value = (target.get(field.replace('bytes', 'bits')) or 0)//8
            if value and widths[field] not in (0, value):
                raise ValueError('inconsistent grid vector lengths')
            widths[field] = value or widths[field]
    result = dict(format='aks-native-grid-plan', version=1,
        platform=bundle.native.manifest['platform'], workers=workers,
        input_names=[n.attr('name') for n in bundle.kernel.inputs
                     if not n.attr('name').startswith('_aks_grid_id_')],
        arguments=data['arguments'], returns=data['returns'], template=template,
        libraries=libraries, domain_library=domain_index,
        workspace_alignment=8 if data['version'] == 4 else 4,
        pool_library=None if runtime is None else 'grid/pool.so',
        requirements=dict(hwcap=caps[0], hwcap2=caps[1], **widths),
        files=[dict(path=name, sha256=digest) for name, digest in sorted(files.items())])
    # Inspection must not attest to a bundle changed while its descriptors were
    # being assembled. This also rechecks all nested ownership/layout proofs.
    bundle._validate()
    for entry in result['files']: remember(entry['path'], entry['sha256'])
    return result
