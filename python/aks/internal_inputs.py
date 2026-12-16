"""Read-only byte buffers appended to internal stage input pointer arrays."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class InternalInput:
    name: str
    size_bytes: int
    alignment: int = 64

    def __post_init__(self):
        if type(self.name) is not str or not self.name:
            raise ValueError('internal input needs a nonempty name')
        if type(self.size_bytes) is not int or not 0 < self.size_bytes < 2**63:
            raise ValueError('internal input byte size must fit positive INT64')
        if (type(self.alignment) is not int or not 1 <= self.alignment <= 4096
                or self.alignment & (self.alignment - 1)):
            raise ValueError('internal input alignment must be a power of two up to 4096')


def descriptors(program):
    inputs = program.internal_inputs
    if type(inputs) is not tuple or any(type(item) is not InternalInput for item in inputs):
        raise ValueError('invalid internal stage input descriptors')
    names = [item.name for item in inputs]
    if len(set(names)) != len(names) or set(names).intersection(n.attr('name') for n in program.kernel.inputs):
        raise ValueError('internal stage input names must be distinct from public inputs')
    return inputs


def metadata(program):
    return [asdict(item) for item in descriptors(program)]
