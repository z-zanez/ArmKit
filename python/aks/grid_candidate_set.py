"""Bounded, sequential full-grid candidates with one shared scratch allocation.

This owns the preparation transaction, not a timing policy. All candidates are
bound before the first execution so writable snapshots describe the same input
state. Estimates include retained outputs, completion oracles and snapshots,
plus conservative runtime bookkeeping; they are not estimates of process RSS.
"""
from dataclasses import dataclass, field
import json
import math

import numpy as np

from .access import input_accesses
from .grid_source_candidates import SourceGridCandidate, _prepare_compiled
from .source_tuning import _argument_paths


def _json(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def _requirements(compiled,arrays,outputs):
    if not math.prod(compiled.grid): raise ValueError('empty grid has no tuning work')
    if any(type(a) is not np.ndarray for a in arrays.values()):
        raise TypeError('candidate set requires native NumPy views')
    names=tuple(r.name for r in input_accesses(compiled.kernel) if r.write)
    paths=_argument_paths(compiled.core.argument_schema)
    effects=sorted((paths[name][0],paths[name][1]) for name in names)
    modified={id(arrays[name]):arrays[name] for name in names}
    output_bytes=math.prod(compiled.grid)*sum(math.prod(n.shape)*n.dtype.itemsize
                                             for n in compiled.kernel.outputs)
    from .grid_outputs import output_aliases
    aliases=output_aliases(compiled.kernel,compiled.core.schedule is None)
    snapshot_output_bytes=math.prod(compiled.grid)*sum(math.prod(n.shape)*n.dtype.itemsize
        for i,n in enumerate(compiled.kernel.outputs) if aliases[i]==i)
    hidden=compiled.core.output_schema==('none',())
    if hidden and outputs is not None:
        raise ValueError('no-result candidates do not accept caller outputs')
    return dict(snapshot_bytes=snapshot_output_bytes+sum(a.nbytes for a in modified.values()),
        output_bytes=output_bytes if outputs is None else 0,
        completion_reference_bytes=output_bytes if hidden else 0,
        bookkeeping_bytes=compiled.memory_estimate.bookkeeping_bytes,
        workspace_bytes=compiled.workspace_bytes),effects


def _shared_output_charge(compiled,row,outputs,position):
    """Public results have identical contracts and use one arena per search."""
    if outputs is None and compiled.core.output_schema!=('none',()) and position:
        row=dict(row,output_bytes=0)
    return row


@dataclass
class PreparedCandidateSet:
    """Own mutually exclusive calls; shared scratch must never run concurrently."""
    calls: tuple
    workspace: np.ndarray
    _report: str
    _closed: bool=field(default=False,init=False)

    @property
    def report(self): return json.loads(self._report)

    def close(self):
        if self._closed:return
        self._closed=True
        error=None
        for call in reversed(self.calls):
            try:call.close()
            except BaseException as exc:
                if error is None:error=exc
        if error is not None:raise error

    def __enter__(self):
        if self._closed:raise RuntimeError('candidate set is closed')
        return self

    def __exit__(self,*exc):self.close()


def prepare_candidate_set(candidates,args,kwargs,*,reference,input_reference=None,
                          outputs=None,workspace=None,repetitions=1,
                          snapshot_limit=1<<30,memory_limit=1<<30,adapter_output_bytes=0):
    """Preflight every candidate before allocating or binding any native call.

    ``memory_limit`` bounds retained scratch, owned outputs/completion oracles,
    writable snapshots and bookkeeping reserves together. Caller tensors and
    independent caller references are not charged again. Compilation artifacts,
    thread stacks and Python metadata are outside this execution-memory budget.
    Explicit caller scratch is charged at its full capacity.
    """
    candidates=tuple(candidates)
    if not candidates or len(candidates)>8 or any(type(c) is not SourceGridCandidate for c in candidates):
        raise ValueError('one to eight source candidates required')
    if any(c.grid_function is not candidates[0].grid_function for c in candidates):
        raise ValueError('candidate set requires one source-grid owner')
    for name,value in (('snapshot_limit',snapshot_limit),('memory_limit',memory_limit),
                       ('adapter_output_bytes',adapter_output_bytes)):
        if type(value) is not int or value<0:raise ValueError(name+' must be a nonnegative integer')
    if type(repetitions) is not int or repetitions<1:raise ValueError('repetitions must be a positive integer')
    if workspace is not None and type(workspace) is not np.ndarray:
        raise TypeError('candidate workspace must be a plain NumPy array')
    contracts={_json(c.record['plan']['result_contract']) for c in candidates}
    if len(contracts)!=1:
        raise ValueError('logical candidates change the public result contract')
    with candidates[0].grid_function.function._borrow():
        bound=[];rows=[];effects=[]
        for position,candidate in enumerate(candidates):
            compiled,arrays=candidate.compile(*args,**kwargs)
            row,effect=_requirements(compiled,arrays,outputs)
            row=_shared_output_charge(compiled,row,outputs,position)
            bound.append((candidate,compiled,arrays));rows.append(row);effects.append(effect)
        if any(effect!=effects[0] for effect in effects):
            raise ValueError('logical candidates change modified source parameters')
        snapshots=sum(row['snapshot_bytes'] for row in rows)
        if snapshots>snapshot_limit:raise ValueError('aggregate candidate snapshots exceed snapshot_limit')
        required=max(row['workspace_bytes'] for row in rows)
        capacity=required if workspace is None else workspace.nbytes
        if capacity<required:raise ValueError('candidate workspace is too small')
        retained=capacity+adapter_output_bytes+sum(sum(row[name] for name in (
            'snapshot_bytes','output_bytes','completion_reference_bytes','bookkeeping_bytes')) for row in rows)
        if retained>memory_limit:raise ValueError('candidate set exceeds memory_limit')
        # Each ordinary binder checks scratch alignment and disjointness against
        # that candidate's tensors and independent numerical references.
        if workspace is None:workspace=np.empty(capacity,'u1')
        shared_outputs=outputs
        first=bound[0][1]
        if outputs is None and first.core.output_schema!=('none',()):
            from .frontend import _restore
            from .grid_outputs import allocate_outputs
            leaves=allocate_outputs(first)
            shared_outputs=_restore(first.core.output_schema,iter(leaves))
        report=dict(candidates=rows,snapshot_bytes=snapshots,snapshot_limit=snapshot_limit,
            workspace_bytes=capacity,retained_bytes=retained,memory_limit=memory_limit,
            scratch_policy='sequential-shared',snapshots_before_execution=True,
            output_policy='shared-public-v1',adapter_output_bytes=adapter_output_bytes)
        calls=[]
        try:
            for candidate,compiled,arrays in bound:
                calls.append(_prepare_compiled(candidate,compiled,arrays,reference=reference,
                    input_reference=input_reference,outputs=shared_outputs,workspace=workspace,
                    repetitions=repetitions,snapshot_limit=snapshot_limit))
        except BaseException:
            # Release every prepared call even if restoring one view fails.
            for call in reversed(calls):
                try:call.close()
                except BaseException:pass
            raise
        return PreparedCandidateSet(tuple(calls),workspace,_json(report))
