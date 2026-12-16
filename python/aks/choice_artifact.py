"""Unloaded serial alternatives using the ordinary choice bundle format."""
from dataclasses import dataclass

from .plan_choice import StrideChoice, _plan_contract
from .runtime import KernelArtifact
from .schedule import Schedule


@dataclass(frozen=True)
class ChoiceArtifact:
    selector: StrideChoice
    branches: tuple

    def __post_init__(self):
        if type(self.selector) is not StrideChoice:
            raise TypeError('serial artifact choice requires a stride selector')
        object.__setattr__(self, 'branches', tuple(self.branches))
        if (len(self.branches) != self.selector.fallback + 1 or
                any(type(b) is not KernelArtifact for b in self.branches)):
            raise ValueError('artifact choice requires serial artifacts and one fallback')
        if tuple(len(n.shape) for n in self.kernel.inputs) != self.selector.input_ranks:
            raise ValueError('choice input ranks differ from kernel')
        if self.selector.output_ranks and self.selector.output_ranks != tuple(len(n.shape) for n in self.kernel.outputs):
            raise ValueError('choice output ranks differ from kernel')
        contract = _plan_contract(self.kernel, self.schedule)
        for branch in self.branches:
            schedule = Schedule(**branch.metadata['metadata']['schedule'])
            if (schedule.threads != 1 or branch.kernel.digest != self.kernel.digest or
                    _plan_contract(branch.kernel, schedule) != contract):
                raise ValueError('artifact choice branches have different contracts')

    @property
    def kernel(self): return self.branches[-1].kernel

    @property
    def schedule(self): return Schedule(**self.branches[-1].metadata['metadata']['schedule'])

    @property
    def workspace_bytes(self): return max(b.workspace_bytes for b in self.branches)

    @property
    def pool(self): return None

    def export(self, destination):
        from .plan_choice_bundle import export_choice
        return export_choice(self, destination)
