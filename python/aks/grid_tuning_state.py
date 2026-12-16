"""Whole-tensor tuning state for an ownership-proven rectangular launch."""

from collections.abc import Mapping
import math

import numpy as np

from .access import input_accesses
from .grid_context import validate_grid
from .group_tuning_state import _signature
from .source_memory import validate_bindings
from .tuning import _poison, _validate


class GridTuningState:
    """Store views per ABI tensor, not per logical program.

    Cross-program ownership must be proved before constructing this state.
    Repeated graph results may share one identical output object. Other outputs
    cannot alias inputs or each other; writable reference inputs
    obey the ordinary reference-binding disjointness contract.
    """

    def __init__(self, kernel, grid, arrays, outputs, reference, *, repetitions,
                 input_reference=None, snapshot_limit=1 << 30):
        grid = validate_grid(grid)
        if not math.prod(grid): raise ValueError('empty grid tuning state')
        if type(repetitions) is not int or repetitions < 1:
            raise ValueError('repetitions must be a positive integer')
        if type(snapshot_limit) is not int or snapshot_limit < 0:
            raise ValueError('snapshot_limit must be a nonnegative integer')
        if any(type(a) is not np.ndarray for a in arrays.values()):
            raise TypeError('grid tuning requires plain NumPy inputs')
        coordinates = {f'_aks_grid_id_{axis}': np.asarray(0, dtype='i4') for axis in range(len(grid))}
        bindings = {n.attr('name'): (arrays | coordinates)[n.attr('name')] for n in kernel.inputs}
        kernel.input_bindings(bindings)
        validate_bindings(kernel, bindings)
        self.outputs = tuple(outputs)
        if len(self.outputs) != len(kernel.outputs):
            raise ValueError('one output per grid result required')
        for index, (a, node) in enumerate(zip(self.outputs, kernel.outputs)):
            if (type(a) is not np.ndarray or a.shape != grid + node.shape or
                    a.dtype != np.dtype(node.dtype.numpy_name) or not a.flags.c_contiguous or
                    not a.flags.writeable or not a.flags.aligned):
                raise ValueError('grid outputs require writable aligned contiguous grid-prefixed shapes')
            if (any(np.shares_memory(a, b) for b in arrays.values()) or any(
                    np.shares_memory(a, b) and not (a is b and node is kernel.outputs[j])
                    for j, b in enumerate(self.outputs[:index]))):
                raise ValueError('grid outputs must not alias inputs or each other')
        names = tuple(r.name for r in input_accesses(kernel) if r.write)
        self.modified_inputs = tuple(arrays[name] for name in names)
        ordinary = tuple(arrays[n.attr('name')] for n in kernel.inputs if n.attr('name') in arrays)
        self.arrays = tuple({id(a): a for a in (*ordinary, *self.outputs)}.values())
        self.signatures = tuple(_signature(a) for a in self.arrays)
        self.writable_arrays = tuple({id(a): a for a in (*self.outputs, *self.modified_inputs)}.values())
        self.snapshot_bytes = sum(a.nbytes for a in self.writable_arrays)
        if self.snapshot_bytes > snapshot_limit:
            raise ValueError('initial writable snapshots exceed snapshot_limit')
        counts = {1, repetitions}
        if isinstance(reference, Mapping):
            if any(type(n) is not int for n in reference) or set(reference) != counts:
                raise ValueError(f'reference counts must be exactly {sorted(counts)}')
            references = reference
        else:
            if names and repetitions > 1:
                raise ValueError('stateful inputs require explicit references by repetition count')
            references = {n: reference for n in counts}

        def checked(values, refs):
            refs = tuple(refs)
            if len(refs) != len(values): raise ValueError('references must match grid tensors')
            for value, ref in zip(values, refs):
                if type(ref) is not np.ndarray:
                    raise ValueError('independent finite reference with matching grid shape required')
                if any(np.shares_memory(ref, a) for a in (*arrays.values(), *self.outputs)):
                    raise ValueError('grid references must not alias bound tensors')
                if ref.shape != value.shape or not np.isfinite(ref).all():
                    raise ValueError('independent finite reference with matching grid shape required')
            return refs

        self.references = {n: checked(self.outputs, refs) for n, refs in references.items()}
        self.input_references = {}
        if names:
            if (not isinstance(input_reference, Mapping) or set(input_reference) != counts or
                    any(type(n) is not int for n in input_reference)):
                raise ValueError(f'input_reference must provide counts {sorted(counts)} for modified inputs')
            for count, row in input_reference.items():
                if not isinstance(row, Mapping) or set(row) != set(names):
                    raise ValueError('input_reference must match modified input names')
                self.input_references[count] = checked(self.modified_inputs, (row[name] for name in names))
        elif input_reference is not None:
            raise ValueError('input_reference requires modified inputs')
        self.initial = tuple(a.copy() for a in self.writable_arrays)
        self.report = dict(protocol='reset-grid-views-before-batch-v1', programs=math.prod(grid),
            references=sorted(counts), input_output_aliases=False, snapshot_bytes=self.snapshot_bytes,
            snapshot_limit=snapshot_limit, reset_timed=False, repetitions_are_consecutive=True,
            poison_output_indices=list(range(len(self.outputs))), modified_inputs=list(names))
        first = {}
        aliases = [first.setdefault(id(a), i) for i, a in enumerate(self.outputs)]
        if aliases != list(range(len(aliases))): self.report['output_aliases'] = aliases

    def check(self):
        if tuple(_signature(a) for a in self.arrays) != self.signatures:
            raise ValueError('grid tuning tensor metadata changed')

    def restore(self):
        self.check()
        for value, initial in zip(self.writable_arrays, self.initial): np.copyto(value, initial)

    def reset(self):
        self.restore()
        _poison(self.outputs, self.references[1])

    def validate(self, count, rtol, atol):
        self.check()
        _validate(self.outputs, self.references[count], rtol, atol)
        if self.modified_inputs:
            _validate(self.modified_inputs, self.input_references[count], rtol, atol)
