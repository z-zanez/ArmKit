"""Whole-program search on compiler-owned alternatives with read-only inputs."""

import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from .graph import _overlap
from .output_layout import validate_output_view
from .runtime import PreparedCall, file_hash
from .tuning import TuningResult, _check_context, _context, _json, _poison, _validate
from .tuning_database import TuningDatabase, TuningRecord, _digest, _identifier
from .tuning_rounds import report_order, paired_rounds
from .tuning_selection import ConfirmationPolicy, confirmation_order, confirmation_summary


def _positive(value, *, integer=False, minimum=0):
    if (type(value) not in ((int,) if integer else (int, float))
            or not math.isfinite(value) or value < minimum):
        raise ValueError('invalid program search number')
    return value


def _validate_request(request):
    if set(request) != {'context', 'variants', 'settings'}:
        raise ValueError('invalid program request fields')
    variants, settings = request['variants'], request['settings']
    if not variants or len({_json(v) for v in variants}) != len(variants):
        raise ValueError('program variants must be nonempty and distinct')
    for variant in variants:
        if set(variant) != {'definition', 'workspace_bytes'} or not isinstance(variant['definition'], dict):
            raise ValueError('invalid program variant')
        _positive(variant['workspace_bytes'], integer=True)
    if set(settings) != {'rounds', 'repetitions', 'warmups', 'max_candidates', 'workspace_limit',
                         'snapshot_limit', 'max_seconds', 'rtol', 'atol', 'policy'}:
        raise ValueError('invalid program settings')
    for name, minimum in (('rounds', 2), ('repetitions', 1), ('warmups', 0), ('max_candidates', 1),
                          ('workspace_limit', 0), ('snapshot_limit', 0)):
        _positive(settings[name], integer=True, minimum=minimum)
    for name in ('rtol', 'atol'):
        _positive(settings[name])
    _positive(settings['max_seconds'], minimum=1e-9)
    if settings['policy'] is not None:
        ConfirmationPolicy(**settings['policy']).validate_space(len(variants), settings['max_candidates'])
    _json(request)


def validate_program_report(report):
    """Validate data and recompute selection without executing stored paths."""
    try:
        if (report['format'] != 'aks-program-tuning' or type(report['version']) is not int or report['version'] != 1
                or report['timing'] != 'complete-native-program-ns' or report['release_accepted'] is not False):
            raise ValueError('invalid program report format')
        request = report['request']
        _validate_request(request)
        variants, settings = request['variants'], request['settings']
        rows = report['candidates']
        if len(rows) != len(variants) or [r['index'] for r in rows] != list(range(len(rows))):
            raise ValueError('invalid program candidate indices')
        rounds = _positive(report['rounds_completed'], integer=True, minimum=2)
        if rounds > settings['rounds']: raise ValueError('too many program rounds')
        retained, measured = 0, []
        for row, variant in zip(rows, variants):
            status = row['status']
            if status not in {'measured', 'budget-skipped', 'workspace-skipped', 'unsupported'}:
                raise ValueError('invalid program candidate status')
            if row['workspace_bytes'] != variant['workspace_bytes']:
                raise ValueError('program resource mismatch')
            if status == 'measured':
                retained += (row['workspace_bytes'] + 7) // 8 * 8
                if row['index'] >= settings['max_candidates']:
                    raise ValueError('program exceeds candidate budget')
                values = row['samples_ns']
                if len(values) != rounds: raise ValueError('incomplete program samples')
                for value in values: _positive(value, minimum=1e-9)
                if (row['median_ns'] != statistics.median(values)
                        or row['p95_ns'] != sorted(values)[math.ceil(len(values)*.95)-1]):
                    raise ValueError('program summary differs from samples')
                if not row['binaries']: raise ValueError('program binary identity missing')
                for binary in row['binaries']:
                    _identifier(binary['sha256'])
                    if type(binary['path']) is not str or not binary['path']: raise ValueError('invalid binary path')
                measured.append(row['index'])
            elif row.get('samples_ns'):
                raise ValueError('unmeasured program has timing samples')
        if not measured or retained != report['retained_workspace_bytes'] or retained > settings['workspace_limit']:
            raise ValueError('program retained workspace mismatch')
        if report['order'] != [[measured[i] for i in report_order(report, len(measured), r)] for r in range(rounds)]:
            raise ValueError('program paired order mismatch')
        selected = min(measured, key=lambda i: (rows[i]['median_ns'], i))
        policy = ConfirmationPolicy(**settings['policy']) if settings['policy'] is not None else None
        if policy is not None:
            confirmation = report['confirmation']
            if (policy.reference_index not in measured or confirmation['candidate_index'] != selected
                    or confirmation['reference_index'] != policy.reference_index):
                raise ValueError('program confirmation candidate mismatch')
            samples = confirmation['samples_ns']
            summary = confirmation_summary(**samples, policy=policy)
            if confirmation['order'] != [confirmation_order(i) for i in range(len(samples['reference']))]:
                raise ValueError('program confirmation order mismatch')
            if selected == policy.reference_index and samples['reference']:
                raise ValueError('reference-only program cannot have confirmation samples')
            if _json(summary) != _json(confirmation['summary']):
                raise ValueError('program confirmation summary mismatch')
            if not summary['accepted']: selected = policy.reference_index
        elif report['confirmation'] is not None:
            raise ValueError('program confirmation requires a policy')
        if type(report['selected']) is not int or report['selected'] != selected:
            raise ValueError('program selected index mismatch')
        timer = report['native_timer']
        _identifier(timer['sha256'])
        if (type(timer['abi']) is not int or timer['abi'] != 1 or timer['clock'] != 'CLOCK_MONOTONIC_RAW'
                or type(timer['path']) is not str or not timer['path']):
            raise ValueError('invalid program native timer')
        _positive(report['elapsed_seconds'])
        _json(report)
        return report
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError('malformed program tuning report') from error


def _report_key(report):
    return _digest(_json(validate_program_report(report)['request']))


def _record(key, digest, text):
    _identifier(key)
    _identifier(digest)
    if _digest(text) != digest or _report_key(json.loads(text)) != key:
        raise ValueError('program database checksum or policy key mismatch')
    return TuningRecord(key, digest, text)


class ProgramTuningDatabase(TuningDatabase):
    """Reuse transactional first-published policies, not cross-run best times."""

    _format = 'aks-program-tuning-database'
    _version = 1
    _report_key = staticmethod(_report_key)
    _record = staticmethod(_record)


def load_program_tuning_report(path):
    envelope = json.loads(Path(path).read_text(encoding='utf-8'))
    if _digest(_json(envelope['report'])) != envelope['sha256']:
        raise ValueError('program report checksum mismatch')
    return validate_program_report(envelope['report'])


def _binaries(call):
    result = {str(call.graph.pool.library): file_hash(call.graph.pool.library)}
    def visit(executable):
        children = getattr(executable, 'artifact_children', getattr(executable, 'children', ()))
        if children:
            for child in children: visit(child)
        else:
            result[str(executable.library)] = file_hash(executable.library)
    for executable in call.graph._executables: visit(executable)
    return [dict(path=path, sha256=digest) for path, digest in sorted(result.items())]


def _tune_program(program, inputs, *, compiler, pool, reference, rtol, atol, environment,
                  outputs=None, database=None, rounds=8, repetitions=4, warmups=2,
                  max_candidates=8, workspace_limit=1 << 30, snapshot_limit=1 << 30,
                  max_seconds=300, policy=None):
    """Compiler adapter supplies pure-program contracts and approved variants.

    Alternatives have disjoint scratch because preparation may install immutable
    constants at different offsets. Search budgets account for their total.
    Stored reports never provide executable callbacks or binary load paths.
    """
    from .pool import NativePool
    if not isinstance(pool, NativePool) or len(pool.cpus) != program.workers or pool.target != program.target:
        raise ValueError('program requires the matching explicit pool and target')
    if database is not None and (not isinstance(database, ProgramTuningDatabase)
                                or database._format != ProgramTuningDatabase._format):
        raise TypeError('expected ProgramTuningDatabase')
    if not isinstance(environment, dict) or not environment:
        raise ValueError('record a nonempty program environment including memory placement')
    if policy is not None and not isinstance(policy, ConfirmationPolicy): raise TypeError('expected ConfirmationPolicy')
    settings = dict(rounds=rounds, repetitions=repetitions, warmups=warmups, max_candidates=max_candidates,
                    workspace_limit=workspace_limit, snapshot_limit=snapshot_limit, max_seconds=float(max_seconds),
                    rtol=rtol, atol=atol, policy=policy.to_dict() if policy is not None else None)
    # Validate before allocation or compilation, including numeric option types.
    _positive(max_seconds, minimum=1e-9)
    variants = tuple(program.variants)
    definitions = [dict(definition=v.to_dict(), workspace_bytes=v.workspace_bytes) for v in variants]
    _validate_request(dict(context={}, variants=definitions, settings=settings))
    inputs = dict(inputs)
    if set(inputs) != {name for name, _, _ in program.input_specs}:
        raise ValueError('program input names differ from contract')
    for name, shape, dtype in program.input_specs:
        array = inputs[name]
        if (type(array) is not np.ndarray or array.shape != shape or array.dtype != np.dtype(dtype)
                or not array.flags.aligned or any(s % array.itemsize for s in array.strides)):
            raise ValueError('program input shape, dtype or alignment mismatch')
    outputs = tuple(np.empty(shape, dtype) for shape, dtype in program.output_specs) if outputs is None else tuple(outputs)
    refs = tuple(reference)
    if len(outputs) != len(program.output_specs) or len(refs) != len(outputs):
        raise ValueError('program output/reference count mismatch')
    for i, (out, ref, (shape, dtype)) in enumerate(zip(outputs, refs, program.output_specs)):
        if type(out) is not np.ndarray or out.shape != shape or out.dtype != np.dtype(dtype):
            raise ValueError('program output shape or dtype mismatch')
        validate_output_view(out)
        if (type(ref) is not np.ndarray or ref.shape != shape or ref.dtype.kind not in 'biuf'
                or np.isnan(ref).any()):
            raise ValueError('program requires independent references without NaNs; signed infinities are allowed')
        if any(_overlap(out, other) for other in (*inputs.values(), *outputs[:i], *refs)):
            raise ValueError('program outputs must not overlap inputs, references or each other')
    snapshot_bytes = sum(a.nbytes for a in (*outputs, *refs))
    if snapshot_bytes > snapshot_limit: raise ValueError('program snapshots exceed snapshot_limit')
    snapshots, refs = tuple(a.copy() for a in outputs), tuple(a.copy() for a in refs)
    arrays = (*inputs.values(), *outputs)
    signatures = tuple(PreparedCall._signature(a) for a in arrays)
    context = _context(compiler, program.target, pool, program, inputs, outputs, environment)
    context['program'] = context.pop('kernel')
    request = dict(context=context, variants=definitions, settings=settings)
    _validate_request(request)
    key = _digest(_json(request))

    def check_context():
        _check_context(context)
        if (list(pool.cpus) != context['pool_cpus'] or pool.target.to_dict() != context['target']
                or _json(compiler.identity) != _json(context['toolchain'])
                or tuple(PreparedCall._signature(a) for a in arrays) != signatures
                or _json(program.to_dict(include_sources=False)) != _json(context['program'])
                or _json([dict(definition=v.to_dict(), workspace_bytes=v.workspace_bytes) for v in variants]) != _json(definitions)):
            raise RuntimeError('program contracts, placement or buffer metadata changed')

    def validate(call):
        _poison(outputs, refs)
        call()
        _validate(outputs, refs, rtol, atol)

    def prepare(index):
        size = variants[index].workspace_bytes
        workspace = np.empty((size+7)//8, 'u8').view('u1')
        call = variants[index].prepare(compiler, pool, inputs, outputs, workspace)
        if len(call.outputs) != len(outputs) or any(a is not b for a, b in zip(call.outputs, outputs)):
            raise RuntimeError('program candidate changed output bindings')
        validate(call)
        check_context()
        return call

    def restore(report):
        validate_program_report(report)
        if _json(report['request']) != _json(request): raise ValueError('program cache context differs')
        index = report['selected']
        call = prepare(index)
        return TuningResult(call, variants[index], report, reused=True)

    check_context()
    try:
        record = database.lookup(key) if database is not None else None
        if record is not None:
            result = restore(record.report)
        else:
            from .native_timing import NativeTimer
            timer = NativeTimer(compiler)
            start = time.perf_counter()
            expired = lambda: time.perf_counter() - start >= max_seconds
            rows, active, retained = [], {}, 0
            for index, variant in enumerate(variants):
                size = (variant.workspace_bytes+7)//8*8
                row = dict(index=index, workspace_bytes=variant.workspace_bytes, samples_ns=[])
                rows.append(row)
                if index >= max_candidates or expired(): row['status'] = 'budget-skipped'
                elif retained + size > workspace_limit: row['status'] = 'workspace-skipped'
                else:
                    try:
                        call = prepare(index)
                    except NotImplementedError as error:
                        row.update(status='unsupported', reason=str(error))
                        continue
                    for _ in range(warmups): validate(call)
                    active[index] = call
                    retained += size
                    row.update(status='prepared', binaries=_binaries(call))
            if not active or (policy is not None and policy.reference_index not in active):
                raise RuntimeError('program reference/candidates do not fit the resource and time budgets')

            def measure(index):
                _poison(outputs, refs)
                value = timer.measure(active[index], repetitions)
                _validate(outputs, refs, rtol, atol)
                return value

            samples, orders = paired_rounds(active, rounds, measure=measure, expired=expired, check_context=check_context)
            for index, values in samples.items():
                rows[index].update(status='measured', samples_ns=values, median_ns=statistics.median(values),
                                   p95_ns=sorted(values)[math.ceil(len(values)*.95)-1])
            selected = min(active, key=lambda i: (rows[i]['median_ns'], i))
            confirmation = None
            if policy is not None:
                confirmation = dict(candidate_index=selected, reference_index=policy.reference_index,
                                    samples_ns=dict(reference=[], candidate=[]), order=[])
                if selected != policy.reference_index:
                    choices = dict(reference=policy.reference_index, candidate=selected)
                    for iteration in range(policy.rounds):
                        if expired(): break
                        check_context()
                        current = confirmation_order(iteration)
                        for name in current: confirmation['samples_ns'][name].append(measure(choices[name]))
                        confirmation['order'].append(current)
                        check_context()
                summary = confirmation_summary(**confirmation['samples_ns'], policy=policy)
                confirmation['summary'] = summary
                if not summary['accepted']: selected = policy.reference_index
            validate(active[selected])
            check_context()
            report = dict(format='aks-program-tuning', version=1, timing='complete-native-program-ns',
                request=request, candidates=rows, selected=selected, order=orders, confirmation=confirmation,
                rounds_completed=len(orders), order_scheme='adjacent-reverse-v1', retained_workspace_bytes=retained, native_timer=timer.evidence,
                elapsed_seconds=time.perf_counter()-start, release_accepted=False)
            validate_program_report(report)
            result = TuningResult(active[selected], variants[selected], report)
            if database is not None:
                check_context()
                record = database.publish(report)
                if record.digest != _digest(_json(report)):
                    # Drop losing scratch before building the committed alternative.
                    active.clear()
                    del result, call
                    result = restore(record.report)
        if database is not None:
            result.cache_key, result.cache_digest = key, record.digest
        return result
    finally:
        for array, snapshot, signature in zip(outputs, snapshots, signatures[len(inputs):]):
            if PreparedCall._signature(array) == signature:
                array[...] = snapshot
