"""Context-bound model proposals for explicit, measurement-confirmed tuning."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re

from .ir import Kernel
from .schedule import Schedule
from .target import Target


_KEY = '_aks_cost_proposal'


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


@dataclass(frozen=True)
class TuningRequest:
    """Detached metadata for a proposer; contains no tensor data or executable handles."""
    _text: str

    @property
    def data(self):
        return json.loads(self._text)

    @property
    def digest(self):
        return _digest(self.data)

    def gemm_profiles(self, compiler):
        """Lower actual candidates without emission, compilation or timing.

        Unsupported GEMM profiling returns None for that candidate. Other
        compiler errors propagate; they must not become model predictions.
        """
        data = self.data
        if compiler.identity != data['context']['toolchain']:
            raise ValueError('proposal profiling toolchain mismatch')
        kernel = Kernel.from_json(_json(data['context']['kernel']))
        target = Target(**data['context']['target'])
        profiles = []
        for config in data['configurations']:
            if 'partition' in config:
                profiles.append(None)
                continue
            try:
                profile = compiler.inspect_gemm_execution(kernel, backend=config['backend'],
                    schedule=Schedule(**config['schedule']), target=target, include_sources=False)
            except NotImplementedError:
                profile = None
            profiles.append(profile)
        return tuple(profiles)


@dataclass(frozen=True)
class TuningProposal:
    """Model output, not a selected executable or proof of model accuracy.

    Proposers must check their calibration domain before setting applicable.
    A missing cost or an inapplicable model retains the full candidate space.
    """
    request_sha256: str
    model_sha256: str
    predicted_ns: tuple
    applicable: bool = False
    reason: str = 'uncalibrated-context'

    def __post_init__(self):
        for value in (self.request_sha256, self.model_sha256):
            if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
                raise ValueError('proposal identities must be SHA256 strings')
        if not isinstance(self.predicted_ns, (tuple, list)) or not self.predicted_ns:
            raise ValueError('nonempty prediction sequence required')
        values = tuple(self.predicted_ns)
        if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v) or v <= 0)
               for v in values):
            raise ValueError('predictions must be positive finite times or None')
        if type(self.applicable) is not bool or not isinstance(self.reason, str) or not self.reason:
            raise ValueError('proposal requires applicability and a reason')
        object.__setattr__(self, 'predicted_ns', values)

    def to_dict(self):
        return json.loads(_json(asdict(self)))


def _request(context, configs, *, rtol, atol, timing, parallel_entry, storage,
             policy, preflight, batch_policy, options):
    return dict(version=1, context=context, configurations=configs,
        rtol=float(rtol), atol=float(atol), timing=timing, parallel_entry=parallel_entry,
        workspace_policy=storage, selection_policy=policy, preflight_policy=preflight,
        batch_policy=batch_policy, search=options)


def _decision(request, proposal, top_k, explore):
    if not isinstance(proposal, TuningProposal):
        raise TypeError('proposer must return TuningProposal')
    count = len(request['configurations'])
    if proposal.request_sha256 != _digest(request):
        raise ValueError('proposal request mismatch')
    if len(proposal.predicted_ns) != count:
        raise ValueError('proposal prediction coverage mismatch')
    if type(top_k) is not int or top_k < 1:
        raise ValueError('top_k must be a positive integer')
    if (not isinstance(explore, (tuple, list)) or any(type(i) is not int or not 0 <= i < count for i in explore)
            or len(set(explore)) != len(explore)):
        raise ValueError('explore requires unique candidate indices')
    protected = {i for i, config in enumerate(request['configurations']) if config['schedule']['threads'] == 1}
    if request['selection_policy'] is not None:
        protected.add(request['selection_policy']['reference_index'])
    protected.update(explore)
    scores = proposal.predicted_ns
    ranking = sorted(range(count), key=lambda i: (math.inf if scores[i] is None else scores[i], i))
    reasons = []
    if not proposal.applicable:
        reasons.append('inapplicable-model')
    if any(v is None for v in scores):
        reasons.append('unknown-prediction')
    if len(protected) > top_k:
        reasons.append('protected-paths-exceed-shortlist')
    retained = list(ranking) if reasons else [i for i in ranking if i in protected]
    if not reasons:
        retained += [i for i in ranking if i not in protected][:max(0, top_k - len(retained))]
    if len(retained) > request['search']['max_candidates']:
        raise ValueError('proposal retains more candidates than max_candidates; increase the explicit budget')
    order = retained + [i for i in ranking if i not in retained]
    return dict(version=1, prediction=proposal.to_dict(), top_k=top_k, explore=list(explore),
        protected=sorted(protected), ranking=ranking, retained=retained, search_order=order,
        mode='full-search' if len(retained) == count else 'shortlist', reasons=reasons,
        hard_max_candidates=request['search']['max_candidates'])


def validate_proposal_report(report):
    saved = report['context']['environment'].get(_KEY)
    if saved is None:
        return
    context = json.loads(_json(report['context']))
    del context['environment'][_KEY]
    options = {k: report['rounds_requested' if k == 'rounds' else k]
               for k in ('rounds', 'repetitions', 'warmups', 'workspace_limit', 'max_seconds')}
    options['max_candidates'] = saved['hard_max_candidates']
    request = _request(context, [r['configuration'] for r in report['candidates']],
        rtol=report['rtol'], atol=report['atol'], timing=report['timing'],
        parallel_entry=report.get('parallel_entry', 'native'), storage=report.get('workspace_policy'),
        policy=report.get('selection_policy'), preflight=report.get('preflight_policy'),
        batch_policy=report.get('batch_policy'), options=options)
    decision = _decision(request, TuningProposal(**saved['prediction']), saved['top_k'], saved['explore'])
    if (decision != saved or report.get('search_order') != decision['search_order']
            or report['max_candidates'] != len(decision['retained'])):
        raise ValueError('proposal evidence differs from measured search')


def tune_proposed(kernel, inputs, configurations, *, proposer, compiler, reference,
                  rtol, atol, environment, top_k=3, explore=(), database=None,
                  outputs=None, pool=None, target=None, rounds=8, repetitions=4,
                  warmups=2, max_candidates=32, workspace_limit=1 << 30, max_seconds=300,
                  policy=None, preflight=None, objective='checked', batch_policy=None,
                  workspace=None, key_inputs=(), parallel_entry='native',
                  input_reference=None, snapshot_limit=1 << 30):
    """Prepare a metadata-only proposal, then use the ordinary checked tuner.

    Proposal preparation is outside the tuner's soft execution-search budget.
    No proposer is invoked on the returned prepared call's execution path.
    Defaults do not install a model or change ordinary tune/tune_cached behavior.
    """
    from .tuning import (_buffers, _context, _check_context, _input_keys, _validate_search,
                         _timing, _parallel_entry, tune)
    from .tuning_database import TuningDatabase, tune_cached
    from .tuning_selection import ConfirmationPolicy
    from .tuning_resources import PreflightPolicy
    from .tuning_batch import validate_batch_policy
    from .tuning_workspace import workspace_policy
    if not callable(proposer):
        raise TypeError('a callable proposer is required')
    if database is not None and not isinstance(database, TuningDatabase):
        raise TypeError('database must be TuningDatabase or None')
    if not isinstance(environment, dict) or _KEY in environment:
        raise ValueError('provide an environment without the reserved proposal key')
    environment = json.loads(_json(environment))
    options = dict(rounds=rounds, repetitions=repetitions, warmups=warmups,
                   max_candidates=max_candidates, workspace_limit=workspace_limit, max_seconds=max_seconds)
    configs = _validate_search(configurations, rtol=rtol, atol=atol, environment=environment, **options)
    options['max_seconds'] = float(max_seconds)
    timing = _timing(objective)
    _parallel_entry(parallel_entry)
    validate_batch_policy(batch_policy, objective, repetitions)
    if policy is not None:
        if not isinstance(policy, ConfirmationPolicy):
            raise TypeError('expected ConfirmationPolicy')
        policy.validate_space(len(configs), len(configs))
    if preflight is not None and not isinstance(preflight, PreflightPolicy):
        raise TypeError('expected PreflightPolicy')
    from .tuning_state import mutable_state, buffers, references, extend_context, reference_options
    state = mutable_state(kernel, inputs, outputs, reference, repetitions=repetitions,
                          input_reference=input_reference, snapshot_limit=snapshot_limit,
                          batch_policy=batch_policy, key_inputs=key_inputs)
    kernel, inputs, outputs, refs = (_buffers(kernel, inputs, outputs, reference) if state is None else buffers(state))
    all_refs = refs if state is None else references(state)
    storage = workspace_policy(workspace, inputs, (*outputs, *all_refs), workspace_limit)
    target = target or Target.host()
    for config in configs:
        if config.schedule.threads > 1 and (pool is None or len(pool.cpus) != config.schedule.threads):
            raise ValueError('parallel candidates require a matching explicit pool')
    _input_keys(inputs, key_inputs)
    context = _context(compiler, target, pool, kernel, inputs, outputs, environment, key_inputs)
    extend_context(context, state)
    _check_context(context)
    request = _request(context, [c.to_dict() for c in configs], rtol=rtol, atol=atol,
        timing=timing, parallel_entry=parallel_entry, storage=storage,
        policy=policy.to_dict() if policy is not None else None,
        preflight=preflight.to_dict() if preflight is not None else None,
        batch_policy=batch_policy.to_dict() if batch_policy is not None else None, options=options)
    try:
        prediction = proposer(TuningRequest(_json(request)))
        decision = _decision(request, prediction, top_k, explore)
        current = _context(compiler, target, pool, kernel, inputs, outputs, environment, key_inputs)
        if context != extend_context(current, state):
            raise RuntimeError('tuning context changed during proposal preparation')
        _check_context(context)
    finally:
        if state is not None: state.restore()
    recorded = dict(environment, **{_KEY: decision})
    options['max_candidates'] = len(decision['retained'])
    common = dict(compiler=compiler, reference=refs, rtol=rtol, atol=atol, environment=recorded,
        outputs=outputs, pool=pool, target=target, policy=policy, preflight=preflight,
        objective=objective, batch_policy=batch_policy, workspace=workspace, key_inputs=key_inputs,
        parallel_entry=parallel_entry, search_order=decision['search_order'], **options)
    if state is not None:
        common.update(reference_options(state))
        state = None
    result = (tune(kernel, inputs, configs, **common) if database is None else
              tune_cached(kernel, inputs, configs, database=database, **common))
    validate_proposal_report(result.report)
    return result
