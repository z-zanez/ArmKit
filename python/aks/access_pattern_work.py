"""Proven access forms at the emission frontier, not bytes or cycle costs."""
PREFIX = '@access-pattern:'
KINDS = ('contiguous_read', 'broadcast_read', 'indexed_read',
         'contiguous_write', 'indexed_write', 'unclassified_memory')


def category(ins):
    from .arm_work import memory_operation
    op, attrs = ins.op, ins.attrs
    if not memory_operation(op):
        return None
    if op == 'arm_gather':
        return 'contiguous_read' if attrs.get('unit_stride') is True else 'indexed_read'
    if op == 'reference_vector_read':
        return 'contiguous_read' if attrs.get('contiguous') is True else 'indexed_read'
    if op in ('arm_scatter_store', 'arm_output_scatter_store'):
        return 'indexed_write'
    if op in ('arm_workspace_load', 'arm_workspace_load_i32'):
        if attrs.get('splat') is True:
            return 'broadcast_read'
        if attrs.get('splat') is False:
            return 'contiguous_read'
    if op in ('arm_workspace_store', 'arm_workspace_store_i32', 'arm_workspace_store_half_bits'):
        return 'contiguous_write'
    return 'unclassified_memory'


def operation_keys(ins, keys):
    kind = category(ins)
    base = keys if type(keys) is tuple else (keys,)
    return base if kind is None else (*base, PREFIX + kind + ':' + ins.op)


def _record(operations):
    return dict(version=1, operations=operations, scope='emission-ir-access-forms',
                active_lane_counts=False, transferred_bytes=False, performance_predicted=False)


def separate(report):
    source = report['operations']
    if source is None:
        return dict(report, access_patterns=_record(None))
    categories, primary = {kind: {} for kind in KINDS}, {}
    for name, bounds in source.items():
        if name.startswith(PREFIX):
            kind, op = name[len(PREFIX):].split(':', 1)
            if kind not in categories:
                raise ValueError('unknown access pattern category')
            categories[kind][op] = bounds
        else:
            primary[name] = bounds
    for counts in categories.values():
        for op, bounds in counts.items():
            total = primary[op]['upper']
            if total is not None and (bounds['upper'] is None or bounds['upper'] > total):
                counts[op] = dict(lower=bounds['lower'], upper=total)
    return dict(report, operations=primary, access_patterns=_record(categories))


def aggregate(stages):
    from .lowered_work import Count
    totals = {kind: {} for kind in KINDS}
    for stage in stages:
        counts = stage['access_patterns']['operations']
        if counts is None:
            return _record(None)
        for kind in KINDS:
            for op, bounds in counts[kind].items():
                totals[kind][op] = totals[kind].get(op, Count()).add(Count(bounds['lower'], bounds['upper']))
    return _record({kind: {op: dict(lower=v.lower, upper=v.upper)
                          for op, v in sorted(counts.items())} for kind, counts in totals.items()})


def validate(work):
    if 'access_patterns' not in work:
        if any('access_patterns' in stage for stage in work['stages']):
            raise ValueError('access pattern stages require aggregate')
        return None
    from .arm_work import memory_operation
    for row in (work, *work['stages']):
        record = row.get('access_patterns')
        if (type(record) is not dict or set(record) != set(_record(None))
                or type(record['version']) is not int or record['version'] != 1
                or record['scope'] != _record(None)['scope']
                or any(record[k] is not False for k in
                       ('active_lane_counts', 'transferred_bytes', 'performance_predicted'))):
            raise ValueError('invalid access pattern contract')
        counts, primary = record['operations'], row['operations']
        if counts is None:
            if primary is not None:
                raise ValueError('unknown access patterns with known primary work')
            continue
        if type(counts) is not dict or set(counts) != set(KINDS) or primary is None:
            raise ValueError('invalid access pattern counts')
        for kind in KINDS:
            if type(counts[kind]) is not dict:
                raise ValueError('invalid access pattern category')
            for op, bounds in counts[kind].items():
                if (type(op) is not str or not memory_operation(op) or op not in primary
                        or type(bounds) is not dict or set(bounds) != {'lower', 'upper'}):
                    raise ValueError('invalid access pattern operation')
                low, high = bounds['lower'], bounds['upper']
                if (type(low) is not int or low < 0
                        or high is not None and (type(high) is not int or high < low)
                        or primary[op]['upper'] is not None and
                           (high is None or high > primary[op]['upper'])):
                    raise ValueError('access pattern exceeds primary bounds')
    if work['access_patterns'] != aggregate(work['stages']):
        raise ValueError('access pattern aggregate differs')
    return work['access_patterns']
