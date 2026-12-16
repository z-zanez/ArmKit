"""Data-only validation for complete source candidates with varying geometry."""
import hashlib
import math
import statistics

from .tuning import _json, _timing, _validate_search, TuningConfig
from .schedule import Schedule
from .tuning_rounds import report_order
from .tuning_selection import ConfirmationPolicy, confirmation_order, confirmation_summary

FORMAT='aks-logical-grid-tuning'


def request_key(request):
    from .logical_cache_request import identity
    return hashlib.sha256(_json(dict(format=FORMAT,version=1,request=identity(request))).encode()).hexdigest()


def report_key(report):
    validate_report(report)
    return request_key(report['request'])


def validate_report(report,*,context=None):
    try:return _validate(report,context)
    except (KeyError,TypeError,IndexError,AttributeError,OverflowError) as exc:
        raise ValueError('invalid logical-grid tuning report') from exc


def _validate(report,context):
    if report.get('format')!=FORMAT or type(report.get('version')) is not int or report['version']!=1:
        raise ValueError('unsupported logical-grid report')
    request=report['request'];settings=request['search'];scope=request['context']
    from .logical_cache_request import validate_origin
    validate_origin(report)
    if context is not None and _json(scope)!=_json(context):raise ValueError('logical-grid context mismatch')
    if scope['timing_scope']!='complete-source-grid-launch':raise ValueError('invalid logical timing scope')
    _validate_search((TuningConfig(Schedule()),),environment=scope['environment'],
        **{k:settings[k] for k in ('rounds','repetitions','warmups','max_candidates',
                                 'workspace_limit','max_seconds','rtol','atol')})
    if type(settings['snapshot_limit']) is not int or settings['snapshot_limit']<0:
        raise ValueError('invalid logical snapshot limit')
    plans=request['candidates'];rows=report['candidates']
    if not 1<=len(plans)<=min(8,settings['max_candidates']) or len(rows)!=len(plans):
        raise ValueError('invalid logical candidate count')
    if [r['index'] for r in rows]!=list(range(len(rows))):raise ValueError('invalid logical indices')
    from .grid_plan_alternatives import identity as candidate_identity
    if len({candidate_identity(p) for p in plans})!=len(plans):raise ValueError('duplicate logical candidates')
    result_contract=plans[0]['plan']['result_contract']
    aliases=result_contract.get('aliases',list(range(len(result_contract['outputs']))))
    if (type(aliases) is not list or len(aliases)!=len(result_contract['outputs'])
            or any(type(a) is not int or not 0<=a<=i or aliases[a]!=a
                   or result_contract['outputs'][i]!=result_contract['outputs'][a]
                   for i,a in enumerate(aliases))):
        raise ValueError('invalid logical output aliases')
    from .grid_budget import GridPlanningBudget,GridMemoryEstimate,tuning_planning_budget
    expected_budget=tuning_planning_budget(settings['workspace_limit'],
        workspace_capacity=request['workspace_capacity'],caller_outputs=bool(scope['outputs']),
        owned_output_bytes=scope.get('framework_output_bytes',0))
    def check_budget(plan):
        # Historical reports predate budget-aware planning and remain readable.
        if 'planning_budget' not in plan:return
        budget=GridPlanningBudget(**plan['planning_budget'])
        if budget!=expected_budget:
            raise ValueError('logical planning budget differs from request')
        memory=GridMemoryEstimate(**{k:v for k,v in plan['memory'].items() if k!='total_bytes'})
        if memory.total_bytes!=plan['memory']['total_bytes'] or budget.rejection(memory) is not None:
            raise ValueError('logical plan exceeds allocation budget')
    for row in plans:check_budget(row['plan'])
    if 'portfolio' in request:
        from .logical_portfolio import costs,select
        portfolio=request['portfolio']
        limit=min(8,settings['max_candidates'])
        from .grid_plan_alternatives import POLICY as STRUCTURAL_POLICY, validate as validate_structural
        structural = portfolio if portfolio['candidate_policy'] == STRUCTURAL_POLICY else None
        if structural is not None:
            portfolio, alternative = validate_structural(structural, limit)
            if alternative['status'] == 'inspected':
                check_budget(alternative['plan'])
                if alternative['graph_costs'] != costs(alternative['plan']):
                    raise ValueError('structural graph costs differ')
        considered=portfolio['considered']
        if 'default_anchor' in portfolio:
            anchor=portfolio['default_anchor']
            if (type(anchor) is not dict or set(anchor)!={'tiles','policy'}
                    or anchor['policy']!='ordinary-entry-v1' or not considered
                    or type(anchor['tiles']) is not dict or not anchor['tiles']
                    or any(type(v) is not int or v<1 for v in anchor['tiles'].values())
                    or anchor['tiles']!=considered[0]['tiles']):
                raise ValueError('invalid ordinary default anchor')
        source_prefilter=portfolio['candidate_policy']=='source-work-prefilter-v1'
        diverse=portfolio['candidate_policy']=='graph-cost-diversity-v1'
        recovered=portfolio['candidate_policy']=='shape-ranked-feasible-v2'
        from .logical_candidates import POLICY as CANDIDATE_POLICY
        shared_candidates=portfolio['candidate_policy']==CANDIDATE_POLICY
        inspected_limit=16 if recovered or source_prefilter or shared_candidates else limit if not diverse or limit<=2 else min(16,2*limit)
        if (portfolio['candidate_policy'] not in ('graph-cost-diversity-v1','shape-ranked-graph-profile-v1',
                                                 'shape-ranked-feasible-v2','source-work-prefilter-v1',CANDIDATE_POLICY)
                or portfolio['inspection_limit']!=inspected_limit
                or not 1<=len(considered)<=inspected_limit
                or (not source_prefilter and [r['shape_rank'] for r in considered]!=list(range(len(considered))))
                or portfolio['compilation_performed'] is not False
                or portfolio['performance_predicted'] is not ('cost_profile' in portfolio)
                or portfolio['selection_changed'] is not False):
            raise ValueError('invalid logical portfolio inspection')
        calibration=None
        if 'cost_profile' in portfolio:
            from .candidate_cost import TargetPerformanceProfile, estimate, extract
            if not shared_candidates:
                raise ValueError('calibration requires the shared candidate pipeline')
            calibration=TargetPerformanceProfile(portfolio['cost_profile'])
            if (calibration.data['context']['workers']!=request['resources']['workers']
                    or calibration.data['context']['cache_bytes']!=request['resources']['cache_bytes']):
                raise ValueError('candidate cost resources differ')
        if source_prefilter:
            from .source_tile_work import validate_source_portfolio
            from .target import Target
            from .types import DType
            from .jit import _NUMPY_TYPES
            target=Target(**request['resources']['target'])
            itemsize=max((DType(_NUMPY_TYPES[spec[1]]).itemsize for _,spec in scope['arguments']
                          if spec[0] in ('tensor','buffer')),default=4)
            lanes=max(1,(target.sme_bits or target.sve_bits or 128)//(8*max(4,itemsize)))
            validate_source_portfolio(portfolio,limit,lanes)
        for row in considered:
            if row['status']=='inspected':
                check_budget(row['plan'])
                if row['graph_costs']!=costs(row['plan']):raise ValueError('logical graph costs differ')
                if calibration is not None and row.get('cost')!=estimate(extract(row['plan']),calibration).to_dict():
                    raise ValueError('candidate calibrated cost differs')
            elif row['status']!='unsupported' or not row.get('reason'):
                raise ValueError('invalid logical portfolio status')
        if recovered:
            ranked=portfolio['ranked_count']
            supported=sum(row['status']=='inspected' for row in considered)
            if (type(ranked) is not int or not limit<len(considered)<=ranked<=16
                    or supported>limit
                    or (supported==limit and considered[-1]['status']!='inspected')
                    or (supported<limit and len(considered)!=ranked)):
                raise ValueError('invalid bounded logical recovery')
        if shared_candidates:
            count=portfolio['ranked_count']
            supported=sum(row['status']=='inspected' for row in considered)
            if (type(count) is not int or not 1<=len(considered)<=count<=16
                    or supported>limit or supported==limit and considered[-1]['status']!='inspected'
                    or supported<limit and len(considered)!=count):
                raise ValueError('invalid shared candidate traversal')
        indices=select(considered,limit) if diverse else [i for i,r in enumerate(considered) if r['status']=='inspected']
        failures=[i for i,row in enumerate(considered) if row['status']!='inspected']
        visible=[considered[i] for i in indices+failures[:max(0,limit-len(indices))]]
        if _json(portfolio['candidates'])!=_json(visible):
            raise ValueError('logical candidates differ from inspected portfolio')
        if structural is not None:visible=structural['candidates']
        retained=[r for r in visible if r['status']=='inspected' and r['plan']['result_contract']==result_contract]
        if _json(retained)!=_json(plans):
            raise ValueError('logical candidates differ from inspected portfolio')
    from .ir import Kernel
    from .access import input_accesses
    import numpy as np
    graph=Kernel.from_json(_json(scope['kernel']))
    modified=[r.name for r in input_accesses(graph) if r.write]
    if (request['resources']['target']!=scope['target'] or
            request['resources']['workers']!=len(scope['pool_cpus'])):
        raise ValueError('logical execution resources differ from context')
    for plan in plans:
        from .grid_context import validate_grid
        if plan['status']!='inspected' or any(type(v) is not int or v<1 for v in plan['tiles'].values()):
            raise ValueError('invalid logical dimensions')
        if not math.prod(validate_grid(tuple(plan['plan']['physical_grid']))):raise ValueError('empty logical work')
        if plan['plan']['result_contract']!=result_contract:raise ValueError('logical result contracts differ')
    if report['timing']!=_timing(settings['objective']):raise ValueError('logical timing mismatch')
    if settings['objective']=='native':
        h=report['native_timer']
        if (h['abi']!=1 or h['clock']!='CLOCK_MONOTONIC_RAW' or not isinstance(h['path'],str)
                or len(h['sha256'])!=64 or any(c not in '0123456789abcdef' for c in h['sha256'])):
            raise ValueError('invalid logical native timer')
    elif 'native_timer' in report:raise ValueError('unexpected native timer')
    measured=[];prepared=[]
    for row,plan in zip(rows,plans):
        status=row['status']
        if status not in ('measured','binary-equivalent','budget-skipped','unsupported'):
            raise ValueError('unfinished logical candidate')
        if status in ('budget-skipped','unsupported'):
            if row.get('samples_ns') or not row.get('reason'):raise ValueError('invalid skipped candidate')
            continue
        prepared.append(row)
        state=row['state']
        if state.get('output_aliases',list(range(len(aliases))))!=aliases:
            raise ValueError('logical output aliases differ from result contract')
        if (state['protocol']!='reset-grid-views-before-batch-v1'
                or state['programs']!=math.prod(plan['plan']['physical_grid'])
                or state['references']!=sorted({1,settings['repetitions']})
                or state['reset_timed'] is not False or state['repetitions_are_consecutive'] is not True
                or state['input_output_aliases'] is not False or state['modified_inputs']!=modified
                or state['poison_output_indices']!=list(range(1 if result_contract['structure']==['none',[]]
                                                              else len(result_contract['outputs'])))
                or type(state['snapshot_bytes']) is not int or state['snapshot_bytes']<0
                or state['snapshot_limit']!=settings['snapshot_limit']):
            raise ValueError('invalid candidate restoration contract')
        identity=row.get('execution_identity')
        if identity is not None:
            from .source_grid_identity import _digest
            contract=identity['contract']
            if (identity['digest']!=_digest(contract) or contract['grid']!=plan['plan']['physical_grid']
                    or contract['workspace']!=plan['plan']['memory']['workspace_bytes']
                    or contract['workers']!=request['resources']['workers']
                    or contract.get('alignment_policy')!='caller-context'
                    or Kernel.from_json(_json(contract['kernel'])).digest!=plan['plan']['graph_sha256']):
                raise ValueError('invalid logical execution identity')
        if status=='binary-equivalent':
            previous=row['equivalent_to']
            if (type(previous) is not int or not 0<=previous<len(rows) or previous==row['index']
                    or (previous>row['index'] and (settings['policy'] is None or previous!=settings['policy']['reference_index']))
                    or rows[previous]['status']!='measured' or identity is None
                    or identity['contract']!=rows[previous].get('execution_identity',{}).get('contract')
                    or row['samples_ns']):raise ValueError('invalid logical equivalence')
        else:
            values=row['samples_ns']
            if (len(values)!=report['rounds_completed'] or any(type(v) not in (float,int) or not math.isfinite(v) or v<=0 for v in values)
                    or row['median_ns']!=statistics.median(values)):
                raise ValueError('invalid logical measurements')
            measured.append(row)
    rounds=report['rounds_completed']
    if not measured or type(rounds) is not int or not 2<=rounds<=settings['rounds']:
        raise ValueError('no complete logical paired rounds')
    if report['order']!=[[measured[i]['index'] for i in report_order(report,len(measured),r)] for r in range(rounds)]:
        raise ValueError('logical candidate order mismatch')
    memory=report['memory']
    if memory.get('output_policy','per-candidate') not in ('per-candidate','shared-public-v1'):
        raise ValueError('invalid logical output allocation policy')
    adapter_bytes=scope.get('framework_output_bytes',0)
    if (type(adapter_bytes) is not int or adapter_bytes<0
            or memory.get('adapter_output_bytes',0)!=adapter_bytes):
        raise ValueError('invalid framework output allocation')
    if 'framework_entry' in scope:
        framework=scope['framework_entry']
        caller_outputs=scope['framework_caller_outputs']
        expected_scope=('native-framework-kernel' if settings['objective']=='native'
                        else 'prepared-source-framework-call')
        owned_bytes=(0 if caller_outputs else sum(math.prod(v['shape'])*np.dtype(v['dtype']).itemsize
                                                 for v in scope['outputs']))
        if (framework['framework'] not in ('cpu-pytorch','cpu-dlpack')
                or type(caller_outputs) is not bool or adapter_bytes!=owned_bytes
                or scope['framework_entry_timing_scope']!=expected_scope
                or (framework['framework']=='cpu-dlpack' and framework.get('copy') is not False)):
            raise ValueError('invalid logical framework contract')
    elif any(k in scope for k in ('framework_output_bytes','framework_caller_outputs','framework_entry_timing_scope')) or adapter_bytes:
        raise ValueError('framework allocation without framework entry')
    if (memory['scratch_policy']!='sequential-shared' or memory['snapshots_before_execution'] is not True
            or len(memory['candidates'])!=len(prepared)):
        raise ValueError('invalid logical memory protocol')
    sums=0
    for position,(row,res) in enumerate(zip(prepared,memory['candidates'])):
        if set(res)!=set(('snapshot_bytes','output_bytes','completion_reference_bytes','bookkeeping_bytes','workspace_bytes')):
            raise ValueError('invalid logical memory record')
        if any(type(n) is not int or n<0 for n in res.values()):raise ValueError('negative logical memory')
        if res['snapshot_bytes']!=row['state']['snapshot_bytes']:raise ValueError('logical snapshot mismatch')
        if res['workspace_bytes']!=plans[row['index']]['plan']['memory']['workspace_bytes']:
            raise ValueError('logical workspace mismatch')
        plan=plans[row['index']]['plan'];output_bytes=plan['memory']['output_bytes']
        from .types import DType
        snapshot_output_bytes=(sum(math.prod(v['shape'])*DType(v['dtype']).itemsize
            for i,v in enumerate(result_contract['outputs']) if aliases[i]==i)
            if 'aliases' in result_contract else output_bytes)
        # Source bindings can repeat the same ndarray object. The state protocol
        # deduplicates that object, while separate alias views remain separate
        # snapshots. Keep both provable bounds without reading any addresses.
        layout=scope['bindings']['views']
        positions={name:i for i,name in enumerate(sorted(scope['inputs']))}
        payloads=[math.prod(scope['inputs'][n]['shape'])*np.dtype(scope['inputs'][n]['dtype']).itemsize for n in modified]
        unique={_json(layout[positions[n]]):size for n,size in zip(modified,payloads)}
        shared_public=(memory.get('output_policy')=='shared-public-v1' and
                       result_contract['structure']!=['none',[]] and position>0)
        if (not snapshot_output_bytes+sum(unique.values())<=res['snapshot_bytes']<=snapshot_output_bytes+sum(payloads)
                or res['output_bytes']!=(0 if scope['outputs'] or shared_public else output_bytes)
                or res['completion_reference_bytes']!=(output_bytes if result_contract['structure']==['none',[]] else 0)
                or res['bookkeeping_bytes']!=plan['memory']['bookkeeping_bytes']):
            raise ValueError('logical retained payload differs from source contracts')
        sums+=sum(n for k,n in res.items() if k!='workspace_bytes')
    snapshots=sum(r['snapshot_bytes'] for r in memory['candidates'])
    capacity=memory['workspace_bytes']
    if (type(capacity) is not int or capacity<max(r['workspace_bytes'] for r in memory['candidates'])
            or snapshots!=memory['snapshot_bytes'] or snapshots>settings['snapshot_limit']
            or memory['retained_bytes']!=capacity+sums+adapter_bytes
            or memory['retained_bytes']-snapshots>settings['workspace_limit']
            or memory['memory_limit']!=settings['workspace_limit']+settings['snapshot_limit']
            or memory['snapshot_limit']!=settings['snapshot_limit']):
        raise ValueError('invalid logical aggregate budget')
    if request['workspace_capacity'] is not None and capacity!=request['workspace_capacity']:
        raise ValueError('logical caller workspace capacity mismatch')
    selected=min(measured,key=lambda r:(r['median_ns'],r['index']))['index']
    policy=None if settings['policy'] is None else ConfirmationPolicy(**settings['policy'])
    if policy is not None:
        policy.validate_space(len(plans),settings['max_candidates'])
        confirmation=report['confirmation'];samples=confirmation['samples_ns']
        if (confirmation['candidate_index']!=selected or confirmation['reference_index']!=policy.reference_index
                or rows[policy.reference_index]['status']!='measured'):
            raise ValueError('invalid logical confirmation candidates')
        summary=confirmation_summary(**samples,policy=policy)
        status=('same-as-reference' if selected==policy.reference_index else
                'complete' if summary['complete'] else 'budget-exhausted')
        if (confirmation['summary']!=summary or confirmation['status']!=status
                or confirmation['order']!=[confirmation_order(i) for i in range(len(samples['reference']))]
                or (selected==policy.reference_index and samples['reference'])):
            raise ValueError('logical confirmation evidence differs')
        if not summary['accepted']:selected=policy.reference_index
    elif 'confirmation' in report:raise ValueError('unexpected logical confirmation')
    if type(report['selected']) is not int or report['selected']!=selected:raise ValueError('invalid logical winner')
    if report['release_accepted'] is not False or report['automatic_policy_changed'] is not False:
        raise ValueError('logical measurements cannot change global defaults')
    return report
