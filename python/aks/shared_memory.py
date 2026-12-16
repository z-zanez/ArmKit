"""Explicit shared atomic roots for one joined parallel batch."""

import numpy as np

from .source_memory import reference_modes


def _root_key(array):
    return array.ctypes.data, array.shape, array.dtype.str, array.strides


def validate_shared_batch(calls, shared):
    """Prove that every overlapping access uses one declared typed atomic root.

    Outputs and scratch never gain sharing permission. Immutable/plain reads
    also cannot overlap an atomic writer, even when the root was declared.
    """
    from .runtime import PreparedCall
    from .access import input_accesses

    if any(not isinstance(call, PreparedCall) for call in calls):
        raise TypeError('pool tasks must be created by Executable.prepare')
    if len({id(call) for call in calls}) != len(calls):
        raise ValueError('a prepared call cannot occur twice in one batch')
    if any(type(a) is not np.ndarray or not a.flags.aligned or not a.flags.c_contiguous
           or a.dtype.hasobject for a in shared):
        raise TypeError('shared roots must be aligned contiguous numpy arrays')
    roots = {_root_key(a) for a in shared}
    if len(roots) != len(shared):
        raise ValueError('shared roots must be distinct')
    if any(np.shares_memory(a, b) for i, a in enumerate(shared) for b in shared[:i]):
        raise ValueError('shared root declarations cannot overlap')

    batches, used = [], set()
    for call in calls:
        kernel = getattr(call.executable, 'kernel', None)
        if kernel is None:
            raise TypeError('shared access requires compiler-derived kernel effects')
        modes = reference_modes(kernel)
        records = input_accesses(kernel)
        if len(records) != len(call.inputs):
            raise ValueError('shared input arity differs from kernel effects')
        accesses = []
        for array, record in zip(call.inputs, records):
            key = _root_key(array)
            declared = key in roots
            atomic = record.reference and modes.get(record.name) == 'atomic'
            if declared:
                if not atomic:
                    raise ValueError('shared roots require exclusively atomic reference accesses')
                used.add(key)
            elif any(np.shares_memory(array, root) for root in shared):
                raise ValueError('shared inputs must bind the exact declared root view and dtype')
            if record.read or record.write:
                accesses.append((array, record.write, key if atomic and declared else None))
        for array in (*call.outputs, call.workspace):
            if any(np.shares_memory(array, root) for root in shared):
                raise ValueError('shared roots cannot overlap outputs or workspaces')
            accesses.append((array, True, None))
        for previous in batches:
            for left, left_write, left_root in accesses:
                for right, right_write, right_root in previous:
                    if not (left_write or right_write) or not np.shares_memory(left, right):
                        continue
                    if left_root is None or left_root != right_root:
                        raise ValueError('parallel overlap requires one declared atomic root; outputs and workspaces remain private')
        batches.append(accesses)
    if used != roots:
        raise ValueError('shared root declaration is not used by any atomic task')
