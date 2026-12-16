"""Instruction provenance for attributed operand-preparation leaf work."""
from dataclasses import replace
from functools import wraps

PREFIX = '@operand-preparation:'
CONTROL = frozenset(('for', 'reduce', 'reduce_group', 'while', 'if',
                     'if_value', 'if_values', 'arm_stream', 'arm_tile', 'vector_phase'))


def mark(block):
    """Copy preparation leaves; preserve lexical/control structure and SSA."""
    return [replace(ins, body=mark(ins.body)) if ins.body else
            replace(ins, operand_preparation=True) if ins.op not in CONTROL else ins
            for ins in block]


def preparation_block(function):
    """Mark every successful packing implementation, including early returns."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        body = function(*args, **kwargs)
        return None if body is None else mark(body)
    return wrapped


def mark_declared(setup, regions):
    """Use original setup boundaries before layout/emission transformations."""
    if not regions:
        return setup
    result = list(setup)
    for region in regions:
        if not 0 <= region.start < region.stop <= len(result):
            raise ValueError('preparation provenance exceeds setup')
        result[region.start:region.stop] = mark(result[region.start:region.stop])
    return result


def operation_keys(ins, *, standalone=False):
    if not ins.body and ins.op not in CONTROL and (
            standalone or ins.operand_preparation):
        return ins.op, PREFIX + ins.op
    return ins.op


def separate(report):
    """Keep primary operation bounds identical; expose an attributed subset."""
    operations = report['operations']
    preparation = None if operations is None else {
        name[len(PREFIX):]: bounds for name, bounds in operations.items() if name.startswith(PREFIX)}
    result = dict(report, operations=None if operations is None else {
        name: bounds for name, bounds in operations.items() if not name.startswith(PREFIX)})
    if result['operations'] is not None:
        result['status'] = ('bounded' if any(v['lower'] != v['upper']
                            for v in result['operations'].values()) else 'exact')
    result['operand_preparation'] = dict(operations=preparation,
        scope='attributed-operand-preparation-leaf-ir',
        complete_preparation_cost=False, machine_instruction_counts=False)
    return result


def aggregate(stages):
    from .lowered_work import Count
    totals = {}
    for stage in stages:
        operations = stage['operand_preparation']['operations']
        if operations is None:
            totals = None
            break
        for name, bounds in operations.items():
            totals[name] = totals.get(name, Count()).add(Count(bounds['lower'], bounds['upper']))
    return dict(operations=None if totals is None else {
        name: dict(lower=value.lower, upper=value.upper) for name, value in sorted(totals.items())},
        scope='attributed-operand-preparation-leaf-ir',
        complete_preparation_cost=False, machine_instruction_counts=False)


def validate(work):
    """Old reports remain unchanged; attributed counts must fit total bounds."""
    if 'operand_preparation' not in work:
        if any('operand_preparation' in stage for stage in work['stages']):
            raise ValueError('preparation work stages require a grid report')
        return None
    def checked(row):
        report = row.get('operand_preparation')
        if (not isinstance(report, dict) or report.get('scope') != 'attributed-operand-preparation-leaf-ir'
                or report.get('complete_preparation_cost') is not False
                or report.get('machine_instruction_counts') is not False):
            raise ValueError('invalid attributed preparation work')
        counts = report.get('operations')
        total = row['operations']
        if counts is None:
            if total is not None:
                raise ValueError('unknown attributed preparation with known total work')
            return
        if not isinstance(counts, dict) or total is None:
            raise ValueError('invalid attributed preparation counts')
        for name, bounds in counts.items():
            if not isinstance(name, str) or name not in total or not isinstance(bounds, dict):
                raise ValueError('invalid attributed preparation operation')
            low, high = bounds.get('lower'), bounds.get('upper')
            if (type(low) is not int or low < 0 or
                    high is not None and (type(high) is not int or high < low)):
                raise ValueError('invalid attributed preparation bound')
            maximum = total[name]['upper']
            # A subset may have a stronger lower bound than the total's
            # independent envelope. Only the total upper bound constrains it.
            if maximum is not None and (high is None or high > maximum):
                raise ValueError('attributed preparation exceeds total work')
    checked(work)
    for stage in work['stages']:
        checked(stage)
    if work['operand_preparation'] != aggregate(work['stages']):
        raise ValueError('attributed preparation aggregate differs')
    counts = work['operand_preparation']['operations']
    if counts is None or any(v['upper'] is None for v in counts.values()):
        return dict(operand_preparation_leaf_work=None)
    return dict(operand_preparation_leaf_work=sum(v['upper'] for v in counts.values()))
