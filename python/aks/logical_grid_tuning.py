"""Opt-in complete-source logical search through checked source entries."""
from dataclasses import dataclass
import statistics
import time

import numpy as np

from .grid_source_candidates import source_grid_candidates
from .grid_candidate_set import prepare_candidate_set,_requirements,_shared_output_charge
from .logical_tiles import Tile,planning_resources
from .logical_grid_report import FORMAT,request_key,validate_report
from .source_tuning import SourceTuningResult,_argument_paths
from .tuning import TuningConfig,TuningResult,_json,_timing,_validate_search,_context,_check_context,_input_keys
from .schedule import Schedule
from .tuning_rounds import paired_rounds
from .tuning_selection import ConfirmationPolicy,confirmation_order,confirmation_summary


def handles(grid_function,args,kwargs,configurations):
    """Explicit configurations retain their existing fixed-geometry path."""
    if configurations is not None:return False
    bound=grid_function.function.definition.signature.bind(*args,**kwargs);bound.apply_defaults()
    if any(isinstance(v,Tile) for v in bound.arguments.values()):return True
    function=grid_function.function
    return (function.schedule is None and
            (function.policy is None or function.policy.reuse == 'auto') and
            any(isinstance(p.default,Tile) for p in bound.signature.parameters.values()))


@dataclass(frozen=True)
class LogicalGridConfiguration:
    """A selected source geometry, not a replacement leaf-kernel schedule."""
    _text:str
    def to_dict(self):
        import json
        return json.loads(self._text)
    @property
    def tiles(self):return self.to_dict()['tiles']


def _execution(call):
    from .source_grid_identity import grid_execution_identity,_digest
    try:
        identity=grid_execution_identity(call)
        # Caller alignment belongs to the request key. Internally allocated
        # scratch/results have only the launcher's minimum alignment guarantee;
        # malloc's incidental cache-line offset must not invalidate replay.
        for view in identity['contract']['buffers']:view.pop('alignment')
        identity['contract']['alignment_policy']='caller-context'
        tile_names={name for name,p in call.compiled.function.definition.signature.parameters.items()
                    if isinstance(p.default,Tile)}
        # Tile integers are compile-time bindings, not native-call operands.
        # Their effects are already fixed by the full graph, physical grid,
        # binary stages and buffer geometry. Keeping unused values here would
        # retime identical executions under different source configurations.
        identity['contract']['arguments']=[row for row in identity['contract']['arguments']
                                           if row[0] not in tile_names]
        identity['contract']['tile_bindings']='compiled-graph'
        identity['digest']=_digest(identity['contract'])
        return identity
    except NotImplementedError:return None


def _take(prepared,index):
    """Restore every snapshot before transferring the selected ordinary call."""
    for item in prepared.calls:item.restore()
    chosen=prepared.calls[index]
    prepared.calls=tuple(item for item in prepared.calls if item is not chosen)
    try:prepared.close()
    except BaseException:
        chosen.close();raise
    return chosen


def tune_logical_grid(grid_function,args,kwargs,*,reference,rtol,atol,environment,
                      configurations,input_reference,outputs,workspace,database,tuning):
    from .grid_tuning import _DEFAULTS,_SEARCH
    from .runtime import Compiler
    from .tuning_database import TuningDatabase
    if tuning is not None and type(tuning) is not dict:raise TypeError('tuning options must be a dictionary')
    if set(tuning or ())-set(_DEFAULTS):raise ValueError('unsupported grid tuning options')
    settings={**_DEFAULTS,**(tuning or {})};_timing(settings['objective'])
    _validate_search((TuningConfig(Schedule()),),rtol=rtol,atol=atol,environment=environment,
        **{k:settings[k] for k in _SEARCH})
    if type(settings['snapshot_limit']) is not int or settings['snapshot_limit']<0:
        raise ValueError('snapshot_limit must be nonnegative')
    if database is not None and type(database) is not TuningDatabase:raise TypeError('grid tuning requires TuningDatabase')
    policy=settings['policy']
    if policy is not None and not isinstance(policy,ConfirmationPolicy):raise TypeError('expected ConfirmationPolicy')
    function=grid_function.function
    previous_resources,previous_pool=function.resources,function.pool
    if function.compiler is None:function.compiler=Compiler()
    function.resources=planning_resources(function)
    try:
        function._get_pool(function.resources.workers)
        from .logical_grid_framework import prepare_entry
        args,kwargs,outputs,workspace,entry=prepare_entry(grid_function,args,kwargs,outputs,workspace,settings)
        if entry is not None:
            reference,input_reference=entry.tree(reference),entry.tree(input_reference)
        return _tune(grid_function,args,kwargs,reference=reference,input_reference=input_reference,
            outputs=outputs,workspace=workspace,rtol=rtol,atol=atol,environment=environment,
            database=database,settings=settings,entry=entry)
    except BaseException:
        if previous_pool is None and function._owned_pool:
            function.pool.close();function.pool,function._owned_pool=None,False
        raise
    finally:function.resources=previous_resources


def _tune(grid_function,args,kwargs,*,reference,input_reference,outputs,workspace,rtol,atol,
          environment,database,settings,entry=None):
    from .grid_context import grid_scope
    from .source_grid import _output_leaves
    function=grid_function.function;start=time.perf_counter()
    expired=lambda:time.perf_counter()-start>=settings['max_seconds']
    if workspace is not None and type(workspace) is not np.ndarray:raise TypeError('NumPy workspace required')
    from .grid_budget import tuning_planning_budget
    budget=tuning_planning_budget(settings['workspace_limit'],
        workspace_capacity=None if workspace is None else workspace.nbytes,caller_outputs=outputs is not None,
        owned_output_bytes=0 if entry is None else entry.owned_output_bytes)
    candidates,inspection=source_grid_candidates(grid_function,args,kwargs,limit=min(8,settings['max_candidates']),
                                                _planning_budget=budget)
    if not candidates:raise RuntimeError('no supported logical candidate')
    contract=candidates[0].record['plan']['result_contract']
    rejected=[dict(tiles=c.tiles,reason='different public result contract') for c in candidates
              if c.record['plan']['result_contract']!=contract]
    candidates=tuple(c for c in candidates if c.record['plan']['result_contract']==contract)
    policy=settings['policy']
    if policy is not None:policy.validate_space(len(candidates),settings['max_candidates'])
    from .grid_source_candidates import bind_candidate
    representative=bind_candidate(function,args,kwargs,candidates[0].tiles)
    bound,arrays,schema=function._bind(representative.args,representative.kwargs)
    with grid_scope(grid_function._resolve(schema)):kernel,structure=function._trace_bound(bound)
    leaves=() if outputs is None else tuple(_output_leaves(outputs,structure))
    if any(type(a) is not np.ndarray for a in leaves):raise TypeError('logical search requires native output views')
    paths=_argument_paths(schema);mapped=[]
    keys=settings['key_inputs']
    if type(keys) not in (list,tuple) or any(type(k) is not str for k in keys) or len(set(keys))!=len(keys):
        raise ValueError('key_inputs must name unique source scalar-array parameters')
    for key in keys:
        matches=[name for name,(parameter,path) in paths.items() if parameter==key and not path]
        if len(matches)!=1:raise ValueError('key_inputs requires used unnested source parameters')
        mapped.append(matches[0])
    scalar_keys=_input_keys(arrays,mapped)
    context=_context(function.compiler,function.resources.target,function.pool,kernel,arrays,leaves,environment,mapped)
    context.update(arguments=schema,returns=structure,timing_scope='complete-source-grid-launch',
        caller_alignment=[int(a.ctypes.data%64) for a in (*arrays.values(),
                          *(leaves if entry is None or entry.caller_outputs else ()),
                          *((workspace,) if type(workspace) is np.ndarray else ()))])
    adapter_bytes=0 if entry is None else entry.owned_output_bytes
    if entry is not None:
        context.update(framework_entry=entry.metadata,framework_output_bytes=adapter_bytes,
            framework_caller_outputs=entry.caller_outputs,
            framework_entry_timing_scope='native-framework-kernel' if settings['objective']=='native'
                                         else 'prepared-source-framework-call')
    search={k:v for k,v in settings.items() if k!='policy'}
    search.update(rtol=rtol,atol=atol,policy=None if policy is None else policy.to_dict())
    if workspace is not None and type(workspace) is not np.ndarray:raise TypeError('NumPy workspace required')
    request=dict(context=context,resources=dict(target=function.resources.target.to_dict(),
        workers=function.resources.workers,cache_bytes=function.resources.cache_bytes),
        candidates=[c.record for c in candidates],search=search,
        portfolio=inspection,
        unsupported=[r for r in inspection['considered'] if r['status']!='inspected'],
        incompatible=rejected,workspace_capacity=None if workspace is None else workspace.nbytes)
    from .logical_cache_request import POLICY as CACHE_IDENTITY, lookup
    request['cache_identity'] = CACHE_IDENTITY
    import json
    request=json.loads(_json(request));key=request_key(request)
    def check():
        _check_context(context)
        if entry is not None:entry.check()
        if list(function.pool.cpus)!=context['pool_cpus'] or _input_keys(arrays,mapped)!=scalar_keys:
            raise RuntimeError('logical tuning execution context changed')
    check()
    record=lookup(database,request,key)
    if record is not None:
        return _restore(candidates,args,kwargs,reference,input_reference,outputs,workspace,settings,
                        rtol,atol,check,record,key,entry)
    rows=[dict(index=i,status='budget-skipped',samples_ns=[],reason='time budget') for i in range(len(candidates))]
    retained=[];indices=[];snapshots=capacity=0;reserved=adapter_bytes
    for index,candidate in enumerate(candidates):
        if expired():break
        try:compiled,values=candidate.compile(*args,**kwargs)
        except NotImplementedError as exc:
            rows[index].update(status='unsupported',reason=str(exc));continue
        memory,_=_requirements(compiled,values,outputs)
        memory=_shared_output_charge(compiled,memory,outputs,len(retained))
        next_capacity=max(capacity,memory['workspace_bytes']) if workspace is None else workspace.nbytes
        next_snapshots=snapshots+memory['snapshot_bytes']
        next_reserved=reserved+sum(memory[k] for k in ('output_bytes','completion_reference_bytes','bookkeeping_bytes'))
        if (next_capacity<memory['workspace_bytes'] or next_capacity+next_reserved>settings['workspace_limit']
                or next_snapshots>settings['snapshot_limit']):
            rows[index]['reason']='aggregate execution memory budget';continue
        capacity,snapshots,reserved=next_capacity,next_snapshots,next_reserved
        retained.append(candidate);indices.append(index)
    if not retained:raise RuntimeError('no logical candidate fits the execution budget')
    prepared=prepare_candidate_set(retained,args,kwargs,reference=reference,input_reference=input_reference,
        outputs=outputs,workspace=workspace,repetitions=settings['repetitions'],
        snapshot_limit=settings['snapshot_limit'],memory_limit=settings['workspace_limit']+settings['snapshot_limit'],
        adapter_output_bytes=adapter_bytes)
    try:
        if entry is not None:
            for item in prepared.calls:item.attach(entry)
        active=dict(zip(indices,prepared.calls));equivalent={}
        timer=None
        if settings['objective']=='native':
            from .native_timing import NativeTimer
            timer=NativeTimer(function.compiler)
        repetitions=settings['repetitions']
        for index,item in active.items():
            check();item.state.check()
            if any(np.shares_memory(arrays[n],a) for n in mapped for a in item.state.writable_arrays):
                raise ValueError('key inputs cannot be modified')
            identity=_execution(item.call)
            rows[index].update(state=item.state.report,execution_identity=identity)
            rows[index].pop('reason',None)
            item.run(1,rtol=rtol,atol=atol);item.run(repetitions,rtol=rtol,atol=atol)
            digest=None if identity is None else identity['digest']
            if digest is not None and (digest not in equivalent or
                    (policy is not None and index==policy.reference_index)):
                equivalent[digest]=index
        measured=[]
        for index,item in active.items():
            identity=rows[index]['execution_identity']
            representative=index if identity is None else equivalent[identity['digest']]
            if representative!=index:
                rows[index].update(status='binary-equivalent',equivalent_to=representative)
            else:
                for _ in range(settings['warmups']):item.run(1,rtol=rtol,atol=atol)
                measured.append(index)
        if policy is not None and policy.reference_index not in measured:
            raise RuntimeError('logical confirmation reference exceeds budget')
        def measure(index):
            item=active[index];item.reset()
            if timer is None:
                before=time.perf_counter_ns()
                for _ in range(repetitions):item.public_call()
                value=(time.perf_counter_ns()-before)/repetitions
            else:
                value=item.measure_native(timer,repetitions)
            item.state.validate(repetitions,rtol,atol)
            return value
        samples,orders=paired_rounds(measured,settings['rounds'],measure=measure,expired=expired,check_context=check)
        for i,values in samples.items():rows[i].update(status='measured',samples_ns=values,median_ns=statistics.median(values))
        selected=min(measured,key=lambda i:(rows[i]['median_ns'],i));confirmation=None
        if policy is not None:
            confirmation=dict(candidate_index=selected,reference_index=policy.reference_index,
                              samples_ns=dict(reference=[],candidate=[]),order=[])
            if selected!=policy.reference_index:
                choices=dict(reference=policy.reference_index,candidate=selected)
                for iteration in range(policy.rounds):
                    if expired():break
                    check();order=confirmation_order(iteration)
                    for name in order:confirmation['samples_ns'][name].append(measure(choices[name]))
                    confirmation['order'].append(order);check()
            summary=confirmation_summary(**confirmation['samples_ns'],policy=policy)
            confirmation.update(summary=summary,status='same-as-reference' if selected==policy.reference_index
                else 'complete' if summary['complete'] else 'budget-exhausted')
            if not summary['accepted']:selected=policy.reference_index
        report=dict(format=FORMAT,version=1,request=request,candidates=rows,selected=selected,
            timing=_timing(settings['objective']),rounds_completed=len(orders),order=orders,
            order_scheme='adjacent-reverse-v1',memory=prepared.report,
            release_accepted=False,automatic_policy_changed=False)
        if timer is not None:report['native_timer']=timer.evidence
        if confirmation is not None:report['confirmation']=confirmation
        validate_report(report)
        if database is not None:
            record=database.publish(report)
            if record.report!=report:
                prepared.close()
                return _restore(candidates,args,kwargs,reference,input_reference,outputs,workspace,
                                settings,rtol,atol,check,record,key,entry)
        active[selected].run(1,rtol=rtol,atol=atol);check()
        chosen=_take(prepared,indices.index(selected))
        return _result(chosen,report,record,False,key)
    finally:prepared.close()


def _restore(candidates,args,kwargs,reference,input_reference,outputs,workspace,settings,rtol,atol,check,record,key,entry=None):
    report=validate_report(record.report)
    if request_key(report['request'])!=key:raise ValueError('logical cache request mismatch')
    index=report['selected']
    if workspace is None:workspace=np.empty(report['memory']['workspace_bytes'],'u1')
    with prepare_candidate_set((candidates[index],),args,kwargs,reference=reference,
            input_reference=input_reference,outputs=outputs,workspace=workspace,
            repetitions=settings['repetitions'],snapshot_limit=settings['snapshot_limit'],
            memory_limit=settings['workspace_limit']+settings['snapshot_limit'],
            adapter_output_bytes=0 if entry is None else entry.owned_output_bytes) as prepared:
        if entry is not None:prepared.calls[0].attach(entry)
        chosen=prepared.calls[0];check()
        current=_execution(chosen.call);saved=report['candidates'][index]['execution_identity']
        if ((current is None)!=(saved is None) or
                (current is not None and current['contract']!=saved['contract'])):
            raise ValueError('restored logical execution differs from measured contract')
        chosen.run(1,rtol=rtol,atol=atol)
        chosen.run(settings['repetitions'],rtol=rtol,atol=atol);check()
        chosen=_take(prepared,0)
        return _result(chosen,report,record,True,key)


def _result(chosen,report,record,reused,key):
    plan=chosen.candidate.record['plan']
    config=LogicalGridConfiguration(_json(dict(tiles=chosen.candidate.tiles,
        schedule=plan['schedule'],composition=plan['composition'],backend=chosen.compiled.core.backend,
        **({"program_grouping": plan["program_grouping"]} if "program_grouping" in plan else {}))))
    measured=TuningResult(chosen.public_call,config,report,reused=reused,executable=chosen.compiled.core.executable)
    result=SourceTuningResult(measured,chosen.compiled,chosen.public_call)
    if record is not None:result.cache_key,result.cache_digest=key,record.digest
    return result
