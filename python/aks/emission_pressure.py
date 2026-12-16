"""Explicit SSA liveness per emitted function, not allocated registers."""
from dataclasses import replace

from .lowering import Instruction
from .register_pressure import structured_register_liveness

BANKS = ('integer_values', 'vector_values', 'scalar_float_values',
         'predicate_values', 'simd_values')
HELPERS = frozenset(('arm_stream', 'arm_tile', 'vector_phase'))


def program_pressure(program, *, explain=False):
    """Separate outlined helpers from their caller before analyzing liveness."""
    functions = []
    remaining = 20000

    def partition(block, depth=0):
        nonlocal remaining
        if depth > 64:
            raise ValueError('function partition nesting budget')
        output = []
        for ins in block:
            remaining -= 1
            if remaining < 0 or len(functions) > 256:
                raise ValueError('function partition budget')
            if ins.op in HELPERS:
                # Helpers receive scalar captures; ABI descriptor pointers are
                # implicit in emission and intentionally not counted here.
                body = partition(ins.body, depth+1)
                functions.append((ins.op, body))
                output.append(Instruction('function_call', ins.result, ins.args))
            elif ins.body:
                output.append(replace(ins, body=partition(ins.body, depth+1)))
            else:
                output.append(ins)
        return output

    try:
        body = partition([*program.setup, *program.body])
    except ValueError as error:
        return dict(status='unknown', reason=str(error), peaks=None, functions=[],
                    scope='emission-function-ssa-liveness', physical_register_count=False,
                    implicit_abi_values_included=False)
    functions.insert(0, ('entry', body))
    rows = []
    for index, (kind, body) in enumerate(functions):
        pressure = structured_register_liveness(body, explain=explain)
        row = dict(index=index, kind=kind, status='known' if pressure is not None else 'unknown')
        if pressure is None:
            row.update(peaks=None, reason='unsupported or over-budget structured liveness')
        else:
            row.update(peaks={name: pressure[name] for name in BANKS},
                       live_in=[dict(name=value.name, dtype=value.dtype) for value in pressure['live_in']])
            if explain:
                row['lifetimes'] = pressure['lifetimes']
        rows.append(row)
    known = all(row['status'] == 'known' for row in rows)
    peaks = {name: max(row['peaks'][name] for row in rows) for name in BANKS} if known else None
    return dict(status='known' if known else 'unknown', peaks=peaks, functions=rows,
                scope='emission-function-ssa-liveness', physical_register_count=False,
                implicit_abi_values_included=False)


def grid_pressure(stages):
    """Serial stage/helper maxima per worker; never multiply by task count."""
    records = [row['register_pressure'] for row in stages]
    known = all(row['status'] == 'known' for row in records)
    return dict(status='known' if known else 'unknown',
        peaks={name: max((row['peaks'][name] for row in records), default=0) for name in BANKS} if known else None,
        scope='complete-grid-per-worker-ssa-liveness', physical_register_count=False,
        implicit_abi_values_included=False)


def validated_grid_pressure(work):
    """Validate report consistency before using explicit SSA counts as costs.

    Absence preserves historical records. This validates internal aggregation,
    not a relationship to physical register allocation or measured latency.
    """
    if 'register_pressure' not in work:
        if any('register_pressure' in stage for stage in work['stages']):
            raise ValueError('register pressure stages require a grid report')
        return None

    def fail():
        raise ValueError('invalid register pressure report')

    def header(report, scope):
        if not isinstance(report, dict):
            fail()
        if (report.get('scope') != scope or
                report.get('physical_register_count') is not False or
                report.get('implicit_abi_values_included') is not False or
                report.get('status') not in ('known', 'unknown')):
            fail()

    def peaks(report):
        value = report.get('peaks')
        if report.get('status') == 'unknown':
            if value is not None:
                fail()
            return None
        if (report.get('status') != 'known' or not isinstance(value, dict) or
                set(value) != set(BANKS) or
                any(type(n) is not int or n < 0 for n in value.values())):
            fail()
        vector, scalar, simd = (value[n] for n in
                               ('vector_values', 'scalar_float_values', 'simd_values'))
        # Different bank maxima may occur at different points.
        if not max(vector, scalar) <= simd <= vector + scalar:
            fail()
        return value

    def aggregate(children):
        return None if any(c is None for c in children) else {
            name: max((c[name] for c in children), default=0) for name in BANKS}

    if work.get('frontier') != 'emission-ir-v1' or work.get('backend') not in ('c', 'llvm'):
        fail()
    reports = []
    for stage in work['stages']:
        report = stage.get('register_pressure')
        header(report, 'emission-function-ssa-liveness')
        functions = report.get('functions')
        if not isinstance(functions, list):
            fail()
        children = []
        for index, function in enumerate(functions):
            if (not isinstance(function, dict) or type(function.get('index')) is not int or
                    function['index'] != index or
                    function.get('kind') not in (('entry',) if index == 0 else HELPERS)):
                fail()
            child = peaks(function)
            if child is not None:
                live = function.get('live_in')
                if not isinstance(live, list) or any(
                    not isinstance(v, dict) or set(v) != {'name', 'dtype'} or
                    not all(type(v[k]) is str for k in ('name', 'dtype')) for v in live):
                    fail()
                if len({(v['name'], v['dtype']) for v in live}) != len(live):
                    fail()
            elif not isinstance(function.get('reason'), str) or not function['reason']:
                fail()
            children.append(child)
        actual = peaks(report)
        if functions:
            if actual != aggregate(children):
                fail()
        elif report['status'] != 'unknown' or not report.get('reason'):
            fail()
        reports.append(actual)
    grid = work['register_pressure']
    header(grid, 'complete-grid-per-worker-ssa-liveness')
    actual = peaks(grid)
    if actual != aggregate(reports):
        fail()
    return grid
