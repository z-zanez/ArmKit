"""Derived ABI access contracts, shared by binding and dependency planning."""

from dataclasses import dataclass

from .ir import Kernel
from .source_memory import accesses, is_reference


@dataclass(frozen=True)
class InputAccess:
    name: str
    reference: bool
    read: bool
    write: bool

    def to_dict(self):
        return dict(name=self.name, reference=self.reference, read=self.read, write=self.write)


def input_accesses(kernel):
    if type(kernel) is Kernel and kernel._has_standard_nodes:
        return kernel._input_accesses
    return _derive_input_accesses(kernel)


def _derive_input_accesses(kernel):
    effects = accesses(kernel) if any(is_reference(n) for n in kernel.inputs) else {}
    return tuple(InputAccess(n.attr('name'), is_reference(n),
                             *(effects.get(n.attr('name'), (False, False))
                               if is_reference(n) else (True, False)))
                 for n in kernel.inputs)


def access_metadata(kernel):
    """Keep immutable-kernel artifact identities unchanged."""
    records = input_accesses(kernel)
    return {'input_access': [r.to_dict() for r in records]} if any(r.reference for r in records) else {}


def validate_access_metadata(kernel, metadata):
    expected = access_metadata(kernel)
    actual = {key: metadata[key] for key in ('input_access',) if key in metadata}
    # Exact scalar types matter: JSON true and 1 compare equal in Python.
    import json
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError('artifact input access contract differs from kernel effects')


def bound_accesses(kernel, inputs, outputs):
    inputs, outputs = tuple(inputs), tuple(outputs)
    records = input_accesses(kernel)
    if len(inputs) != len(records) or len(outputs) != len(kernel.outputs):
        raise ValueError('bound access arity differs from the kernel')
    reads = tuple(a for a, r in zip(inputs, records) if r.read)
    writes = tuple(a for a, r in zip(inputs, records) if r.write) + outputs
    return reads, writes
