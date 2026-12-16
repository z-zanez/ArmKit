"""Opt-in placement reuse with immutable evidence and transactional publication."""
from dataclasses import asdict
import json

from .placement_policy import (placement_context, validate_transfer_report,
                               _restore_transfer_report)
from .placement_tuning import _prepare_search, _transfer_state, tune_transfer
from .tuning import _json
from .tuning_database import TuningDatabase, TuningRecord, _digest, _identifier


_FORMAT = 'aks-placement-database'
_VERSION = 1
_OPTIONS = ('rounds', 'repetitions', 'warmups', 'max_candidates', 'max_seconds')


def _key(context, placements, options, policy, state_policy=None):
    options = dict(options, max_seconds=float(options['max_seconds']))
    request = dict(format=_FORMAT, version=_VERSION, context=context,
        placements=placements, search=options, confirmation=policy)
    if state_policy is not None: request['state_policy'] = state_policy
    return _digest(_json(request))


def _report_key(report):
    report = validate_transfer_report(report)
    return _key(report['context'], [row['placement'] for row in report['candidates']],
                {name: report[name] for name in _OPTIONS},
                report.get('confirmation', {}).get('policy'), report.get('state_policy'))


def _record(key, digest, text):
    _identifier(key)
    _identifier(digest)
    if len(text.encode('utf-8')) > 64 << 20:
        raise ValueError('placement database report exceeds 64 MiB')
    if _digest(text) != digest:
        raise ValueError('placement database report checksum mismatch')
    if _report_key(json.loads(text)) != key:
        raise ValueError('placement database policy key mismatch')
    return TuningRecord(key, digest, text)


class PlacementDatabase(TuningDatabase):
    """Explicit placement database, separate from numerical schedule policies.

    Shares transactional first-publication, immutable history and conditional
    invalidation with TuningDatabase. Use a trusted file on a filesystem with
    working SQLite locks/durability; no code or recorded binary path is loaded.
    """

    _format = _FORMAT
    _version = _VERSION
    _report_key = staticmethod(_report_key)
    _record = staticmethod(_record)


def tune_transfer_cached(executable, inputs, *, database, runtime, memory_pool,
                         outputs, reference, rtol, atol, environment, placements=None,
                         workspace=None, rounds=8, repetitions=4, warmups=1,
                         max_candidates=32, pool_limit=None, max_seconds=300,
                         policy=None, key_inputs=(), input_reference=None, snapshot_limit=1 << 30):
    """Check exact policy context; search only on a genuine database miss.

    Matching includes the ordered candidate space, search/confirmation budgets,
    binary/package/resource identity and caller's memory/accuracy contract.
    Hits recheck current data against an independent reference without timing.
    Concurrent misses retain both reports; the first committed policy wins.
    The caller must provide exclusive access to buffers, runtime and allocator.
    """
    if not isinstance(database, PlacementDatabase):
        raise TypeError('an explicit PlacementDatabase is required')
    options = dict(rounds=rounds, repetitions=repetitions, warmups=warmups,
                   max_candidates=max_candidates, max_seconds=max_seconds)
    from .tuning_state import reference_options
    with _transfer_state(executable, inputs, outputs, reference, runtime,
                         input_reference, snapshot_limit, key_inputs) as state:
        executable, inputs, outputs, refs, configs, limit, environment = _prepare_search(
            executable, inputs, runtime=runtime, memory_pool=memory_pool, outputs=outputs,
            reference=reference, rtol=rtol, atol=atol, environment=environment,
            placements=placements, workspace=workspace, pool_limit=pool_limit,
            policy=policy, key_inputs=key_inputs, state=state, **options)
        context = placement_context(executable, inputs, outputs, runtime, memory_pool,
                                    workspace, environment, rtol, atol, limit, key_inputs, state=state)
        key = _key(context, [asdict(p) for p in configs], options,
                   None if policy is None else policy.to_dict(), None if state is None else state.report)
        record = database.lookup(key)
        common = dict(runtime=runtime, memory_pool=memory_pool, outputs=outputs,
            reference=refs, rtol=rtol, atol=atol, environment=environment,
            placements=configs, workspace=workspace, pool_limit=limit, key_inputs=key_inputs)
        if state is not None: common.update(reference_options(state))
    state = None
    if record is None:
        result = tune_transfer(executable, inputs, policy=policy, **common, **options)
        if _report_key(result.report) != key:
            raise RuntimeError('placement context changed before publication')
        record = database.publish(result.report)
        if record.digest == _digest(_json(result.report)):
            result.cache_key, result.cache_digest = key, record.digest
            return result
        # Release the losing plan's pool leases before preparing the winner.
        del result
    result = _restore_transfer_report(record.report, executable, inputs, **common)
    result.cache_key, result.cache_digest = key, record.digest
    return result
