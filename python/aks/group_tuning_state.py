"""Repeatable live-in state and independent end-of-graph references for tuning."""

from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np

from .graph import _overlap, _plan_accesses
from .access import bound_accesses, input_accesses
from .group import KernelGroup, _bindings
from .output_layout import validate_output_view
from .program_bundle import _buffer_layout
from .tuning import _poison, _validate


def binding_layout(arrays):
    """Address-free storage IDs follow logical occurrence, not allocator order."""
    views, groups = _buffer_layout(arrays)
    slots = {}
    for view in views:
        old = view['storage']
        if old not in slots: slots[old] = len(slots)
        view['storage'] = slots[old]
    sizes = [0] * len(slots)
    for old, new in slots.items(): sizes[new] = groups[old][1] - groups[old][0]
    return dict(views=views, storage_bytes=sizes)


def _signature(array):
    return (array.ctypes.data, array.shape, array.strides, array.dtype,
            bool(array.flags.writeable), bool(array.flags.aligned))


class GroupTuningState:
    """Reset writable views; read-only input aliases are never written through.

    Reference entries describe every output view at the END of the entire graph,
    including views subsequently overwritten by another member. Stateful programs
    require explicit references after one and after N consecutive executions.
    """

    def __init__(self, group, inputs, outputs, reference, *, repetitions, dependencies=(),
                 snapshot_limit=1 << 30, input_reference=None, validation_counts=None):
        if not isinstance(group, KernelGroup): raise TypeError('expected KernelGroup')
        if type(repetitions) is not int or repetitions < 1:
            raise ValueError('repetitions must be a positive integer')
        if type(snapshot_limit) is not int or snapshot_limit < 0:
            raise ValueError('snapshot_limit must be a nonnegative integer')
        self.inputs = _bindings(inputs, len(group.kernels))
        if any(type(a) is not np.ndarray for values in self.inputs for a in values.values()):
            raise TypeError('group tuning requires plain NumPy inputs')
        self.group = group.bind(self.inputs)
        from .source_memory import validate_bindings
        for kernel, values in zip(self.group.kernels, self.inputs):
            validate_bindings(kernel, values)
        self.modified_names = tuple(tuple(r.name for r in input_accesses(k) if r.write)
                                    for k in self.group.kernels)
        self.modified_inputs = tuple(values[name] for values, names in zip(self.inputs, self.modified_names)
                                     for name in names)
        if outputs is None:
            outputs = tuple(tuple(np.empty(n.shape, n.dtype.numpy_name) for n in k.outputs)
                            for k in self.group.kernels)
        self.outputs = tuple(tuple(row) for row in outputs)
        if len(self.outputs) != len(self.group.kernels):
            raise ValueError('one output tuple per group member required')
        for kernel, row in zip(self.group.kernels, self.outputs):
            if len(row) != len(kernel.outputs): raise ValueError('one buffer per member output required')
            for node, out in zip(kernel.outputs, row):
                if (type(out) is not np.ndarray or out.shape != node.shape
                        or out.dtype != np.dtype(node.dtype.numpy_name)):
                    raise ValueError('invalid group tuning output buffer')
                validate_output_view(out)
        self.flat_outputs = tuple(a for row in self.outputs for a in row)
        self.flat_inputs = tuple(values[n.attr('name')] for k, values in zip(self.group.kernels, self.inputs)
                                 for n in k.inputs)
        self.arrays = tuple({id(a): a for a in (*self.flat_inputs, *self.flat_outputs)}.values())
        self.signatures = tuple(_signature(a) for a in self.arrays)
        self.unique_outputs = tuple({id(a): a for a in self.flat_outputs}.values())
        self.writable_arrays = tuple({id(a): a for a in (*self.flat_outputs, *self.modified_inputs)}.values())
        self.snapshot_bytes = sum(a.nbytes for a in self.writable_arrays)
        if self.snapshot_bytes > snapshot_limit:
            raise ValueError('initial writable snapshots exceed snapshot_limit')
        empty = np.empty(0, 'u1')
        guards = [SimpleNamespace(inputs=tuple(values[n.attr('name')] for n in k.inputs),
                                  outputs=row, workspace=empty)
                  for k, values, row in zip(self.group.kernels, self.inputs, self.outputs)]
        for kernel, guard in zip(self.group.kernels, guards):
            guard.reads, guard.writes = bound_accesses(kernel, guard.inputs, guard.outputs)
        self.plan = _plan_accesses(guards, dependencies=dependencies)
        self.dependencies = tuple((e.source, e.target) for e in self.plan.edges if 'explicit' in e.reasons)
        aliases = any(_overlap(a, b) for a in self.flat_outputs for b in self.flat_inputs)
        counts = {1, repetitions}
        if validation_counts is not None:
            if (not isinstance(validation_counts, (tuple, list))
                    or any(type(n) is not int or n < 1 for n in validation_counts)
                    or not counts <= set(validation_counts)):
                raise ValueError('invalid validation execution counts')
            counts = set(validation_counts)
        if isinstance(reference, Mapping):
            if (any(type(n) is not int or n < 1 for n in reference) or set(reference) != counts):
                raise ValueError(f'reference counts must be exactly {sorted(counts)}')
            references = dict(reference)
        else:
            if (aliases or self.modified_inputs) and repetitions > 1:
                raise ValueError('stateful inputs require explicit references by repetition count')
            references = {n: reference for n in counts}
        self.references = {}
        for count, rows in references.items():
            rows = tuple(tuple(row) for row in rows)
            if len(rows) != len(self.outputs) or any(len(r) != len(o) for r, o in zip(rows, self.outputs)):
                raise ValueError('references must match grouped outputs')
            flat = tuple(a for row in rows for a in row)
            for out, ref in zip(self.flat_outputs, flat):
                if (type(ref) is not np.ndarray or ref.shape != out.shape
                        or not np.isfinite(ref).all()):
                    raise ValueError('independent finite group reference with matching shape required')
                if any(_overlap(ref, a) for a in self.arrays):
                    raise ValueError('group references must not alias any bound tensor')
            self.references[count] = flat
        self.input_references = {}
        if self.modified_inputs:
            if (not isinstance(input_reference, Mapping) or set(input_reference) != counts
                    or any(type(n) is not int for n in input_reference)):
                raise ValueError(f'input_reference must provide counts {sorted(counts)} for modified inputs')
            for count, rows in input_reference.items():
                rows = tuple(rows)
                if (len(rows) != len(self.inputs) or any(not isinstance(row, Mapping) or set(row) != set(names)
                        for row, names in zip(rows, self.modified_names))):
                    raise ValueError('input_reference must match modified input names per member')
                flat = tuple(row[name] for row, names in zip(rows, self.modified_names) for name in names)
                for value, ref in zip(self.modified_inputs, flat):
                    if (type(ref) is not np.ndarray or ref.shape != value.shape
                            or not np.isfinite(ref).all()):
                        raise ValueError('independent finite modified-input reference with matching shape required')
                    if any(_overlap(ref, a) for a in self.arrays):
                        raise ValueError('input references must not alias any bound tensor')
                self.input_references[count] = flat
        elif input_reference is not None:
            raise ValueError('input_reference requires modified inputs')
        self.poison_indices = tuple(i for i, a in enumerate(self.flat_outputs)
                                    if not any(_overlap(a, b) for b in self.flat_inputs))
        self.initial = tuple(a.copy() for a in self.writable_arrays)
        self.report = dict(protocol='reset-output-views-before-batch-v1',
                           references=sorted(counts), input_output_aliases=aliases,
                           snapshot_bytes=self.snapshot_bytes, snapshot_limit=snapshot_limit,
                           reset_timed=False, repetitions_are_consecutive=True,
                           poison_output_indices=list(self.poison_indices))
        if self.modified_inputs:
            self.report.update(protocol='reset-writable-views-before-batch-v2',
                               modified_inputs=[list(names) for names in self.modified_names])

    def check(self):
        if tuple(_signature(a) for a in self.arrays) != self.signatures:
            raise ValueError('group tuning tensor metadata changed')

    def restore(self):
        self.check()
        for out, initial in zip(self.writable_arrays, self.initial): np.copyto(out, initial)

    def reset(self):
        self.restore()
        _poison(tuple(self.flat_outputs[i] for i in self.poison_indices),
                tuple(self.references[1][i] for i in self.poison_indices))

    def validate(self, count, rtol, atol):
        self.check()
        _validate(self.flat_outputs, self.references[count], rtol, atol)
        if self.modified_inputs:
            _validate(self.modified_inputs, self.input_references[count], rtol, atol)
