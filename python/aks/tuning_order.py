"""Explicit candidate preparation priority, separate from balanced timing order."""


def validate_search_order(order, count):
    if order is None:
        return list(range(count))
    if (not isinstance(order, (tuple, list)) or len(order) != count
            or any(type(i) is not int for i in order) or set(order) != set(range(count))):
        raise ValueError('search_order must be a complete permutation of candidate indices')
    return list(order)


def prepare_search_order(order, count, max_candidates, reference_index=None):
    priority = validate_search_order(order, count)
    allowed = set(priority[:max_candidates])
    if reference_index is not None:
        if reference_index not in allowed:
            raise ValueError('confirmation reference must fit the ordered candidate budget')
        priority.remove(reference_index)
        priority.insert(0, reference_index)
    return priority, allowed


def validate_order_report(report):
    if 'search_order' not in report:
        return
    rows = report['candidates']
    if report['search_order'] is None:
        raise ValueError('explicit search_order cannot be null')
    ref = report.get('selection_policy', {}).get('reference_index')
    _, allowed = prepare_search_order(report['search_order'], len(rows), report['max_candidates'], ref)
    for index, row in enumerate(rows):
        if index not in allowed:
            if (row['status'] != 'budget-skipped' or row['samples_ns']
                    or row.get('build_attempted', False)
                    or any(k in row for k in ('preflight', 'binaries', 'workspace_bytes'))):
                raise ValueError('candidate outside ordered budget was inspected or measured')
