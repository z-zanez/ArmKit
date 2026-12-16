"""Unloaded shared preparation/compute stages for JIT and offline builds."""
from dataclasses import dataclass
from pathlib import Path

from .runtime import file_hash


@dataclass(frozen=True)
class StageArtifact:
    stage: object
    library: Path
    metadata: dict

    def validate(self):
        suffix = '.ll' if self.metadata['metadata']['backend'] == 'llvm' else '.c'
        source = self.library.with_name('kernel' + suffix)
        if (self.library.is_symlink() or source.is_symlink()
                or file_hash(self.library) != self.metadata['library_sha256']
                or file_hash(source) != self.metadata['metadata']['source_sha256']):
            raise ValueError('shared grid artifact changed before loading')


@dataclass(frozen=True)
class SharedPackingArtifact:
    lowering: object
    binaries: tuple
    target: object
    domain: object = None

    @property
    def shared_extent(self):
        return (self.lowering.shared_bytes + 63) // 64 * 64

    def workspace_bytes(self, workers):
        return self.lowering.resources(workers)['workspace_bytes']

    def validate(self):
        for artifact in self.binaries:
            artifact.validate()
        if self.domain is not None:
            self.domain.validate()

    def load(self, *, current_target=None):
        from .shared_launch import _StageBinary
        from .grid_shared_launch import CompiledSharedPacking
        from .grid_shared_domain import DomainBinary
        # Validate every numerical stage and the scheduling adapter before
        # loading any library. No caller buffers or process addresses are kept.
        self.validate()
        from .target import Target
        current_target = current_target or Target.host()
        binaries = []
        for artifact in self.binaries:
            binary = _StageBinary(artifact.stage, artifact.library, artifact.metadata)
            binary._check_target(current_target)
            binaries.append(binary)
        domain = (DomainBinary(self.domain.library, self.domain.metadata)
                  if self.domain is not None else None)
        return CompiledSharedPacking(self.lowering, tuple(binaries), self.target, domain)


def compile_shared_artifact(plan, compiler, backend, target):
    """Compile all stages without loading a kernel or constructing a pool."""
    from .grid_shared_launch import stage_sources
    from .grid_shared_domain import source, metadata
    binaries = []
    for stage, text, record in stage_sources(plan, compiler, backend, target):
        library, saved = compiler._build_artifact(text, backend, record)
        binaries.append(StageArtifact(stage, Path(library), saved))
    domain = None
    if plan.domain_axes:
        library, saved = compiler._build_artifact(source(plan), 'c', metadata(plan, compiler))
        domain = StageArtifact(None, Path(library), saved)
    return SharedPackingArtifact(plan, tuple(binaries), target, domain)
