"""Typed scalar-integer and predicate work at the emission frontier.

These are execution counts of IR operations, not hardware instructions,
memory addresses, register allocation, or a cycle prediction.
"""
PREFIX = '@typed-execution:'
INTEGER_OPS = frozenset(('add', 'sub', 'mul', 'idiv', 'trunc_div', 'rem',
    'minimum', 'maximum', 'cast', 'select', 'lt', 'le', 'gt', 'ge', 'eq', 'ne',
    'and', 'or', 'logical_and', 'logical_or', 'logical_xor', 'logical_not',
    'shift_left', 'shift_right'))
PREDICATE_TYPES = frozenset(('vpred', 'vpred16', 'vpred64', 'vpred8'))
KINDS = ('scalar_integer', 'predicate')


def category(ins):
    result = ins.result
    if result is None:
        return None
    if result.dtype in PREDICATE_TYPES:
        return 'predicate'
    if (result.dtype in ('i32', 'i64', 'bool') and ins.op in INTEGER_OPS
            and all(a.dtype in ('i32', 'i64', 'bool') for a in ins.args)):
        return 'scalar_integer'
    return None


def operation_keys(ins, keys):
    kind = category(ins)
    base = keys if type(keys) is tuple else (keys,)
    return base if kind is None else (*base, PREFIX + kind + ':' + ins.op)


def _record(operations):
    return dict(version=1, operations=operations,
                scope='typed-emission-ir-execution-counts',
                machine_instruction_counts=False, performance_predicted=False)


def separate(report):
    source = report['operations']
    if source is None:
        return dict(report, typed_execution=_record(None))
    typed = {kind: {} for kind in KINDS}
    primary = {}
    for name, bounds in source.items():
        if name.startswith(PREFIX):
            kind, op = name[len(PREFIX):].split(':', 1)
            if kind not in typed:
                raise ValueError('unknown typed execution category')
            typed[kind][op] = bounds
        else:
            primary[name] = bounds
    # Correlated-loop sums may know the total more precisely than a branch
    # projection. A typed subset cannot execute more often than that total.
    for counts in typed.values():
        for op, bounds in counts.items():
            total = primary[op]['upper']
            upper = bounds['upper']
            if total is not None and (upper is None or upper > total):
                counts[op] = dict(lower=bounds['lower'], upper=total)
    return dict(report, operations=primary, typed_execution=_record(typed))


def aggregate(stages):
    from .lowered_work import Count
    totals = {kind: {} for kind in KINDS}
    for stage in stages:
        counts = stage['typed_execution']['operations']
        if counts is None:
            return _record(None)
        for kind in KINDS:
            for op, value in counts[kind].items():
                previous = totals[kind].get(op, Count())
                totals[kind][op] = previous.add(Count(value['lower'], value['upper']))
    return _record({kind: {op: dict(lower=value.lower, upper=value.upper)
                          for op, value in sorted(totals[kind].items())}
                    for kind in KINDS})


def validate(work):
    if 'typed_execution' not in work:
        if any('typed_execution' in stage for stage in work['stages']):
            raise ValueError('typed execution stages require aggregate')
        return None
    def checked(row):
        record = row.get('typed_execution')
        if (type(record) is not dict or set(record) != set(_record(None))
                or type(record.get('version')) is not int or record['version'] != 1
                or record.get('scope') != _record(None)['scope']
                or record.get('machine_instruction_counts') is not False
                or record.get('performance_predicted') is not False):
            raise ValueError('invalid typed execution contract')
        counts, primary = record['operations'], row['operations']
        if counts is None:
            if primary is not None:
                raise ValueError('unknown typed execution with known primary work')
            return
        if type(counts) is not dict or set(counts) != set(KINDS) or primary is None:
            raise ValueError('invalid typed execution counts')
        for kind in KINDS:
            if type(counts[kind]) is not dict:
                raise ValueError('invalid typed execution category')
            for op, bounds in counts[kind].items():
                if (type(op) is not str or op not in primary or type(bounds) is not dict
                        or set(bounds) != {'lower', 'upper'}
                        or kind == 'scalar_integer' and op not in INTEGER_OPS):
                    raise ValueError('invalid typed execution operation')
                low, high = bounds['lower'], bounds['upper']
                if (type(low) is not int or low < 0
                        or high is not None and (type(high) is not int or high < low)
                        or primary[op]['upper'] is not None and
                           (high is None or high > primary[op]['upper'])):
                    raise ValueError('typed execution exceeds primary bounds')
    checked(work)
    for stage in work['stages']:
        checked(stage)
    if work['typed_execution'] != aggregate(work['stages']):
        raise ValueError('typed execution aggregate differs')
    counts = work['typed_execution']['operations']
    return {kind + '_work': None if counts is None or
            any(value['upper'] is None for value in counts[kind].values()) else
            sum(value['upper'] for value in counts[kind].values()) for kind in KINDS}
