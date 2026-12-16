"""Transactional group-policy reuse with immutable measurement history."""

import json

from .group_policy import report_key, request_key, _restore_group_request
from .group_tuning import _group_request, _tune_group_request
from .tuning import _json
from .tuning_database import TuningDatabase, TuningRecord, _digest, _identifier


_FORMAT = 'aks-group-tuning-database'


def _record(key, digest, text):
    _identifier(key)
    _identifier(digest)
    if _digest(text) != digest: raise ValueError('group database report checksum mismatch')
    if report_key(json.loads(text)) != key: raise ValueError('group database policy key mismatch')
    return TuningRecord(key, digest, text)


class GroupTuningDatabase(TuningDatabase):
    """Separate group schema, using the ordinary transactional history rules."""

    _format = _FORMAT
    _version = 1
    _report_key = staticmethod(report_key)
    _record = staticmethod(_record)


def tune_group_cached(group, inputs, configurations, *, database, **options):
    """Explicit lookup/search/restore; no SQL transaction spans compilation/run.

    Exact misses search. Invalid reports and correctness failures raise, never
    become silent misses. Concurrent publication keeps the first committed
    policy and preserves every valid report, not the fastest result across runs.
    """
    if not isinstance(database, GroupTuningDatabase) or database._format != _FORMAT:
        raise TypeError('an explicit GroupTuningDatabase is required')
    request = _group_request(group, inputs, configurations, **options)
    key = request_key(request)
    record = database.lookup(key)
    if record is None:
        result = _tune_group_request(request)
        request.check_context()
        if report_key(result.report) != key: raise RuntimeError('group context changed before publication')
        record = database.publish(result.report)
        if record.digest == _digest(_json(result.report)):
            result.cache_key, result.cache_digest = key, record.digest
            return result
        del result  # Release the losing search's scratch before restoring the committed policy.
    result = _restore_group_request(record.report, request)
    result.cache_key, result.cache_digest = key, record.digest
    return result
