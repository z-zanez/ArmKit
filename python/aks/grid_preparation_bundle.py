"""Reconstruct per-program preparation artifacts without a compiler process."""

from dataclasses import asdict
import json
from pathlib import Path
import shutil

from .bundle import _elf, _requirements
from .composition_preparation import _preparation_sources
from .grid_preparation import restore_grid_preparations, CompiledGridPreparation
from .runtime import file_hash


def _same(left, right):
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def export_grid_preparation(preparation, root):
    plan = preparation.plan
    entries = []
    for index, (node, binary) in enumerate(preparation.stages):
        artifact = binary.metadata
        metadata = artifact['metadata']
        suffix = '.c' if metadata['backend'] == 'c' else '.ll'
        paths = dict(library=f'preparations/{index}/kernel.so', source=f'preparations/{index}/kernel{suffix}')
        for key, original in (('library', binary.library), ('source', binary.library.with_name('kernel'+suffix))):
            original = Path(original)
            if original.is_symlink(): raise ValueError('linked grid preparation artifact')
            expected = artifact['library_sha256'] if key == 'library' else metadata['source_sha256']
            if file_hash(original) != expected: raise ValueError('grid preparation artifact changed')
            destination = root/paths[key]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, destination)
            if file_hash(destination) != expected or file_hash(original) != expected:
                raise ValueError('grid preparation artifact changed during export')
        entries.append(dict(node=list(node), artifact=artifact, **paths))
    return dict(bindings=json.loads(plan.bindings), plan=plan.preflight.to_dict(),
                tasks=[asdict(task) for task in plan.tasks], stages=entries)


def validate_grid_preparation(bundle, plan, compiler):
    saved = bundle._manifest['shared_preparation']
    if (type(saved) is not dict or set(saved) != {'bindings', 'plan', 'tasks', 'stages'}
            or type(saved['stages']) is not list or not saved['stages']):
        raise ValueError('invalid grid preparation manifest')
    restored = restore_grid_preparations(plan, saved['bindings'], compiler=compiler)
    if (not _same(restored.preflight.to_dict(), saved['plan'])
            or not _same([asdict(task) for task in restored.tasks], saved['tasks'])):
        raise ValueError('grid preparation plan differs from reconstructed bindings')
    expected = _preparation_sources(restored.preflight, plan, compiler)
    if len(expected) != len(saved['stages']): raise ValueError('grid preparation artifact count differs')
    for index, ((node, spec, source, metadata), entry) in enumerate(zip(expected, saved['stages'])):
        suffix = '.c' if plan.backend == 'c' else '.ll'
        if (type(entry) is not dict or set(entry) != {'node', 'artifact', 'library', 'source'}
                or not _same(entry['node'], node) or type(entry['artifact']) is not dict
                or not _same(entry['artifact'].get('metadata'), metadata)
                or entry['library'] != f'preparations/{index}/kernel.so'
                or entry['source'] != f'preparations/{index}/kernel{suffix}'):
            raise ValueError('grid preparation artifact differs from reconstructed source')
        _requirements(metadata, staged=True)
        if (file_hash(bundle._path(entry['library'])) != entry['artifact'].get('library_sha256')
                or file_hash(bundle._path(entry['source'])) != metadata['source_sha256']
                or bundle._path(entry['source']).read_text(encoding='utf-8') != source):
            raise ValueError('grid preparation binary or source identity mismatch')
        if _elf(bundle._path(entry['library'])) != bundle._manifest['platform']:
            raise ValueError('grid preparation platform mismatch')
    return restored, tuple((node, spec) for node, spec, _, _ in expected)


def load_grid_preparation(bundle):
    from .shared_launch import _StageBinary
    stages = tuple((node, _StageBinary(spec, bundle._path(entry['library']), entry['artifact']))
        for (node, spec), entry in zip(bundle._preparation_specs, bundle._manifest['shared_preparation']['stages']))
    return CompiledGridPreparation(bundle._preparation_plan, stages)
