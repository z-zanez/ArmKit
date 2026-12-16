"""Unloaded source compositions using the existing stage and storage contracts."""
from dataclasses import dataclass
from pathlib import Path
import shutil

from .runtime import file_hash


@dataclass(frozen=True)
class CompositionArtifact:
    plan: object
    children: tuple
    pool_library: Path | None
    pool_sha256: str | None
    tuning_configuration: object = None
    _preparation: object = None

    @property
    def workspace_bytes(self): return self.plan.workspace_bytes


def compile_composition(plan, compiler, *, runtime=True):
    from .bundle import _elf
    from .pool import build_pool_library
    if plan.estimate.workers != 1 or any(stage.schedule.threads != 1 for stage in plan.stages):
        raise ValueError('unloaded source composition requires the default serial stage plan')
    children = tuple(compiler.compile(stage.kernel, backend=plan.backend,
        schedule=stage.schedule, target=plan.target) for stage in plan.stages)
    if any(child.workspace_bytes != estimate.workspace_bytes
           for child, estimate in zip(children, plan.estimate.members)):
        raise ValueError('composition compilation differs from inspection')
    library = Path(build_pool_library(compiler)) if runtime else None
    system = _elf(library if runtime else children[0].library)
    if any(_elf(child.library) != system for child in children):
        raise ValueError('composition and pool libraries require different platforms')
    return CompositionArtifact(plan, children, library, file_hash(library) if runtime else None)


def export_runtime(artifact, root):
    from .bundle import _elf
    if artifact.pool_library is None:
        raise ValueError('source composition has no standalone pool runtime')
    destination = root / 'runtime'
    destination.mkdir()
    if artifact.pool_library.is_symlink(): raise ValueError('linked pool artifact is unsupported')
    library = destination / 'pool.so'
    shutil.copyfile(artifact.pool_library, library)
    if file_hash(library) != artifact.pool_sha256 or file_hash(artifact.pool_library) != artifact.pool_sha256:
        raise ValueError('pool library differs from compiled artifact hash')
    if _elf(library) != _elf(artifact.children[0].library):
        raise ValueError('composition pool platform mismatch')
    header = Path(__file__).parent / 'native/pool.h'
    shutil.copyfile(header, destination / 'pool.h')
    return dict(file='runtime/pool.so', sha256=artifact.pool_sha256,
                header_sha256=file_hash(destination / 'pool.h'), workers=artifact.plan.estimate.workers)


def validate_runtime(bundle):
    from .bundle import _elf, _compatible_pool_header
    value = bundle.manifest['runtime']
    if (type(value) is not dict or set(value) != {'file', 'sha256', 'header_sha256', 'workers'}
            or value['file'] != 'runtime/pool.so' or type(value['workers']) is not int
            or value['workers'] != bundle.native.plan.estimate.workers):
        raise ValueError('invalid source composition runtime')
    if (file_hash(bundle._path(value['file'])) != value['sha256']
            or file_hash(bundle._path('runtime/pool.h')) != value['header_sha256']
            or not _compatible_pool_header(value['header_sha256'])
            or _elf(bundle._path(value['file'])) != bundle.native.manifest['platform']):
        raise ValueError('source composition runtime identity mismatch')


def load_composition(bundle, pool):
    from .composition import CompiledComposition
    from .group import GroupedExecutable
    with pool._borrow():
        loaded = bundle.native.load()
        plan = loaded.plan
        group = GroupedExecutable(plan.group, loaded.children, tuple(s.schedule for s in plan.stages),
                                  pool, plan.estimate)
        return CompiledComposition(plan, group)
