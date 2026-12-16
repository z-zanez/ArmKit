"""Complete source-grid candidates for searches that vary logical geometry.

Candidate compilation uses the ordinary grid entry, including aggregation and
shared preparations. A logical tile is never substituted into a leaf kernel.
This adapter owns neither a selector nor a process-wide tuning policy.
"""
from dataclasses import dataclass,field
import json
import math

import numpy as np

from .access import input_accesses
from .grid_tuning_state import GridTuningState
from .jit import JITFunction, _NUMPY_TYPES
from .logical_tile_plans import inspect_candidates
from .logical_tiles import planning_resources
from .source_grid import PreparedGrid, _output_leaves
from .source_tuning import _argument_paths, _modified_references, _result_references
from .types import TensorType


def _json(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def _metadata(value):
    if type(value) in (tuple,list): return type(value)(_metadata(v) for v in value)
    if type(value) is np.ndarray:
        dtype=_NUMPY_TYPES.get(value.dtype.name)
        if dtype is None or not value.dtype.isnative: raise TypeError('unsupported candidate dtype')
        return TensorType(value.shape,dtype)
    return value


def _context(function):
    resources=function.resources
    if resources is None: raise ValueError('candidate search requires frozen execution resources')
    return dict(target=resources.target.to_dict(),workers=resources.workers,cache_bytes=resources.cache_bytes,
        backend=function.backend,schedule=None if function.schedule is None else function.schedule.to_dict(),
        policy=None if function.policy is None else function.policy.to_dict(),toolchain=function.compiler.identity)


def bind_candidate(function,args,kwargs,tiles):
    """Use the inspected geometry without overriding explicit source integers."""
    from .logical_tiles import Tile
    bound=function.definition.signature.bind(*args,**kwargs)
    bound.apply_defaults()
    for name,value in tiles.items():
        requested=bound.arguments[name]
        if isinstance(requested,Tile) and requested==bound.signature.parameters[name].default:
            bound.arguments[name]=value
        elif type(requested) is not int or requested!=value:
            raise ValueError('explicit logical tile differs from candidate')
    return bound


@dataclass(frozen=True)
class SourceGridCandidate:
    """Detached plan metadata plus the live source owner needed to compile it."""
    grid_function: object
    _record: str
    _schema: str
    _context_record: str

    @property
    def record(self): return json.loads(self._record)

    @property
    def tiles(self): return self.record['tiles']

    def compile(self,*args,**kwargs):
        function=self.grid_function.function
        with function._borrow():
            if _json(_context(function))!=self._context_record:
                raise ValueError('source candidate execution context changed')
            # Search-selected values replace only omitted/default Tile values;
            # explicit user integers remain authoritative.
            bound=bind_candidate(function,args,kwargs,self.tiles)
            traced,arrays,schema=function._bind_for_compile(bound.args,bound.kwargs)
            if _json(schema)!=self._schema:
                raise ValueError('source candidate argument contract changed')
            plan=self.record['plan']
            from .grid_budget import GridPlanningBudget
            budget=GridPlanningBudget(**plan['planning_budget']) if 'planning_budget' in plan else None
            grouping = plan.get("program_grouping", "auto")
            options = {} if grouping == "auto" else {"_program_grouping": grouping}
            compiled=self.grid_function._compile(traced,schema,planning_budget=budget,**options)
            from .grid_outputs import result_contract
            results=result_contract(compiled.kernel,compiled.grid,compiled.core.output_schema,
                                    compiled.core.schedule is None)
            if (compiled.kernel.digest!=plan['graph_sha256'] or list(compiled.grid)!=plan['physical_grid']
                    or compiled.workspace_bytes!=plan['memory']['workspace_bytes']
                    or _json(results)!=_json(plan['result_contract'])):
                raise RuntimeError('compiled grid differs from inspected candidate')
            return compiled,arrays


def source_grid_candidates(grid_function,args,kwargs,*,limit=4,_planning_budget=None):
    """Plan geometry from metadata under the actual execution-resource context.

    A temporary metadata-only owner avoids mutating a live pool or its target.
    Source definitions and the normal grouping/packing planners are shared.
    Unsupported rows remain in the returned report, not silently discarded.
    """
    function=grid_function.function
    with function._borrow():
        if function.compiler is None:
            raise ValueError('source candidate inspection requires a compiler')
        context=_json(_context(function))
        resources=planning_resources(function)
        from .grid_budget import pool_storage
        from .grid_shared_launch import supports_shared_runtime
        storage=pool_storage(function.pool) if function.pool is not None else None
        shared_runtime=function.pool is None or supports_shared_runtime(function.pool._handle)
        bound=function.definition.signature.bind(*args,**kwargs)
        bound.apply_defaults()
        for name,value in tuple(bound.arguments.items()): bound.arguments[name]=_metadata(value)
        with JITFunction(function.definition,compiler=function.compiler,resources=resources,
                         schedule=function.schedule,backend=function.backend,policy=function.policy) as offline:
            report=inspect_candidates(offline[grid_function.grid],bound.args,bound.kwargs,limit=limit,
                                      _storage=storage,_shared_runtime=shared_runtime,
                                      _planning_budget=_planning_budget)
            from .grid_plan_alternatives import extend
            report = extend(offline[grid_function.grid], bound, report, limit=limit,
                            storage=storage, shared_runtime=shared_runtime,
                            planning_budget=_planning_budget)
            candidates=[]
            for row in report['candidates']:
                if row['status']!='inspected': continue
                selected=bound.signature.bind(*bound.args,**bound.kwargs)
                selected.arguments.update(row['tiles'])
                _,_,schema=offline._bind_artifact(selected.args,selected.kwargs)
                candidates.append(SourceGridCandidate(grid_function,_json(row),_json(schema),context))
        return tuple(candidates),report


@dataclass
class PreparedSourceCandidate:
    """One complete native call and its independent repeated-execution oracle."""
    candidate: SourceGridCandidate
    compiled: object
    call: PreparedGrid
    state: GridTuningState
    _closed: bool=field(default=False,init=False)
    _entry: object=field(default=None,init=False,repr=False)
    _wrapped: object=field(default=None,init=False,repr=False)

    def attach(self,entry):
        if self._closed or self._entry is not None:raise RuntimeError('candidate cannot be rebound')
        expected=tuple(r.name for r in input_accesses(entry.kernel) if r.write)
        actual=tuple(r.name for r in input_accesses(self.compiled.kernel) if r.write)
        if expected!=actual:raise ValueError('logical candidate changes framework write effects')
        self._wrapped=entry.wrap_compiled(self.compiled,self.call.native_call)
        self._entry=entry

    @property
    def public_call(self):return self.call if self._wrapped is None else self._wrapped.prepared

    def reset(self):
        if self._entry is None:self.state.reset()
        else:self._entry.reset(self.state)

    def restore(self):
        if self._entry is None:self.state.restore()
        else:self._entry.restore(self.state)

    def measure_native(self,timer,count):
        if self._entry is not None:return self._entry.measure(timer,self._wrapped,count)
        with self.call._borrow():return timer.measure(self.call.native_call,count)

    def run(self,count,*,rtol,atol):
        if self._closed: raise RuntimeError('source candidate is closed')
        if type(count) is not int or count not in self.state.references:
            raise ValueError('no reference for requested execution count')
        try:
            self.reset()
            for _ in range(count): self.public_call()
            self.state.validate(count,rtol,atol)
        except BaseException:
            self.restore()
            raise

    def close(self):
        if self._closed: return
        self._closed=True
        try:self.restore()
        finally:
            try:
                if self._wrapped is not None:self._wrapped.close()
            finally:self.call.close()

    def __enter__(self):
        if self._closed: raise RuntimeError('source candidate is closed')
        return self
    def __exit__(self,*exc): self.close()


def prepare_source_candidate(candidate,args,kwargs,*,reference,input_reference=None,
                             outputs=None,workspace=None,repetitions=1,snapshot_limit=1<<30):
    """Bind a checked candidate using the ordinary native source-grid launcher.

    The search owner must prepare candidates before running any of them and
    budget the sum of retained state snapshots. Framework adapters provide
    plain NumPy views here, just as for the existing grid tuning state.
    """
    if type(snapshot_limit) is not int or snapshot_limit<0:
        raise ValueError('snapshot_limit must be a nonnegative integer')
    compiled,arrays=candidate.compile(*args,**kwargs)
    return _prepare_compiled(candidate,compiled,arrays,reference=reference,
        input_reference=input_reference,outputs=outputs,workspace=workspace,
        repetitions=repetitions,snapshot_limit=snapshot_limit)


def _prepare_compiled(candidate,compiled,arrays,*,reference,input_reference,
                      outputs,workspace,repetitions,snapshot_limit):
    """Bind an already inspected specialization without tracing it again."""
    if any(type(value) is not np.ndarray for value in arrays.values()):
        raise TypeError('source candidate state requires native NumPy views')
    if not math.prod(compiled.grid): raise ValueError('empty grid has no tuning work')
    schema=compiled.core.output_schema
    names=tuple(r.name for r in input_accesses(compiled.kernel) if r.write)
    from .grid_outputs import allocate_outputs,output_aliases
    aliases=output_aliases(compiled.kernel,compiled.core.schedule is None)
    output_bytes=math.prod(compiled.grid)*sum(math.prod(n.shape)*n.dtype.itemsize
        for i,n in enumerate(compiled.kernel.outputs) if aliases[i]==i)
    modified_bytes=sum(a.nbytes for a in {id(arrays[name]):arrays[name] for name in names}.values())
    if output_bytes+modified_bytes>snapshot_limit:
        raise ValueError('candidate snapshots exceed snapshot_limit')
    paths=_argument_paths(compiled.core.argument_schema)
    modified=_modified_references(input_reference,names,paths)
    refs=_result_references(reference,schema,modified,mutable=bool(names),grid=compiled.grid)
    leaves=(allocate_outputs(compiled)
            if outputs is None else tuple(_output_leaves(outputs,schema)))
    state=GridTuningState(compiled.kernel,compiled.grid,arrays,leaves,refs,
        repetitions=repetitions,input_reference=modified,snapshot_limit=snapshot_limit)
    from .tuning_workspace import workspace_policy
    # In addition to launch-time tensor checks, reject scratch overlapping an
    # independent oracle before any preparation can overwrite that oracle.
    references=tuple(v for rows in (*state.references.values(),*state.input_references.values()) for v in rows)
    workspace_policy(workspace,arrays,(*leaves,*references),
                     max(compiled.workspace_bytes,0 if workspace is None else workspace.nbytes))
    call=compiled._prepare_numpy(arrays,outputs=leaves,workspace=workspace)
    return PreparedSourceCandidate(candidate,compiled,PreparedGrid(call,schema,compiled=compiled),state)
