"""Keep source tuning identity independent of explanatory cost diagnostics."""
POLICY = 'execution-plan-v1'


def identity(request):
    # Reports written before this policy retain their exact historical keys.
    if 'cache_identity' not in request:
        return request
    if request['cache_identity'] != POLICY:
        raise ValueError('unsupported logical cache identity')
    result = {key: value for key, value in request.items()
              if key not in ('portfolio', 'unsupported', 'incompatible')}
    rows = []
    for candidate in request['candidates']:
        row = {key: value for key, value in candidate.items()
               if key not in ('graph_costs', 'heuristic', 'shape_rank', 'variant_of')}
        row['plan'] = {key: value for key, value in row['plan'].items()
                       if key not in ('lowered_work', 'work_classification')}
        rows.append(row)
    # Preserve order, all executable plan fields, sources, layouts, budgets,
    # context and numerical/search policies. Unknown new fields remain keyed.
    result['candidates'] = rows
    return result


def lookup(database, request, key):
    if database is None:
        return None
    record = database.lookup(key)
    if record is not None or request.get('cache_identity') != POLICY:
        return record
    from .logical_grid_report import request_key
    legacy = dict(request)
    legacy.pop('cache_identity')
    previous = database.lookup(request_key(legacy))
    if previous is None:
        return None
    # Exact legacy-request match, not a scan or a nearest-context match.
    # Publishing preserves immutable history and first-publication semantics.
    rebound = previous.report
    rebound['request'] = request
    rebound['cache_source_digest'] = previous.digest
    return database.publish(rebound)


def validate_origin(report):
    identity(report['request'])
    if 'cache_source_digest' in report:
        digest = report['cache_source_digest']
        if (report['request'].get('cache_identity') != POLICY
                or type(digest) is not str or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError('invalid logical cache source digest')
