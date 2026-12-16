"""Measured whole-grid source launches using shared search/state primitives."""

import math
import os
import statistics
import time
from types import SimpleNamespace

import numpy as np

from .access import input_accesses
from .grid_context import grid_scope
from .grid_memory import prove_grid_shape
from .group_tuning_state import binding_layout
from .grid_tuning_state import GridTuningState
from .jit import CompiledFunction
from .source_grid import CompiledGrid, GridFunction, PreparedGrid
from .source_tuning import SourceTuningResult, _leaves, _argument_paths, _modified_references, _result_references
from .tuning import (TuningConfig, TuningResult, _validate_search, _context, _check_context,
                     _input_keys, _json, _timing, _composition_plan, _candidate_binaries)
from .tuning_order import prepare_search_order
from .tuning_rounds import paired_rounds
from .tuning_selection import ConfirmationPolicy, confirmation_order, confirmation_summary
from .tuning_workspace import workspace_policy
from .tuning_progress import notify


_DEFAULTS = dict(rounds=8, repetitions=4, warmups=2, max_candidates=32,
                 workspace_limit=1 << 30, max_seconds=300, snapshot_limit=1 << 30,
                 objective='checked', policy=None, key_inputs=())
_SEARCH = ('rounds', 'repetitions', 'warmups', 'max_candidates', 'workspace_limit', 'max_seconds')


def _program_bindings(kernel, arrays, grid, outputs=None):
    coordinates = {f'_aks_grid_id_{axis}': np.asarray(0, 'i4') for axis in range(len(grid))}
    values = arrays | coordinates
    inputs = {n.attr('name'): values[n.attr('name')] for n in kernel.inputs}
    local = (None if outputs is None else tuple(
        a.reshape((math.prod(grid),) + n.shape)[:1].reshape(n.shape)
        for a, n in zip(outputs, kernel.outputs)))
    return inputs, local


def discover_configurations(function, kernel, compiler, target, settings, grid, arrays=None):
    if function.schedule is not None:
        return (TuningConfig(function.schedule, function.backend),)
    from .auto_schedule import _source_schedule_plan, _composition_alternatives
    plan = _source_schedule_plan(kernel, compiler=compiler, target=target, backend=function.backend,
        threads=1, workspace_limit=settings['workspace_limit'] // math.prod(grid))
    inputs = None if arrays is None else _program_bindings(kernel, arrays, grid)[0]
    return _composition_alternatives(plan, kernel, compiler, target,
        SimpleNamespace(cpus=range(1)), inputs=inputs).configurations


def tune_grid(grid_function, args, kwargs, *, reference, rtol, atol, environment,
              configurations, input_reference, outputs, workspace, database, tuning, _search_space=None):
    if tuning is not None and not isinstance(tuning, dict): raise TypeError('tuning options must be a dictionary')
    if set(tuning or ()) - set(_DEFAULTS):
        raise ValueError('unsupported grid tuning options: ' + str(sorted(set(tuning) - set(_DEFAULTS))))
    settings = {**_DEFAULTS, **(tuning or {})}
    _timing(settings['objective'])
    if type(settings['snapshot_limit']) is not int or settings['snapshot_limit'] < 0:
        raise ValueError('snapshot_limit must be a nonnegative integer')
    if database is not None:
        from .tuning_database import TuningDatabase
        if type(database) is not TuningDatabase: raise TypeError('grid tuning requires TuningDatabase')
    function = grid_function.function
    bound, arrays, schema = function._bind(args, kwargs)
    grid = grid_function._resolve(schema)
    grid_function = GridFunction(function, grid)
    automatic = configurations is None and function.schedule is None
    count = math.prod(grid)
    if not count: raise ValueError('empty grids execute no work and cannot be tuned')
    with grid_scope(grid): kernel, structure = function._trace_bound(bound)
    output_bytes = count * sum(math.prod(n.shape) * np.dtype(n.dtype.numpy_name).itemsize for n in kernel.outputs)
    if output_bytes > settings['snapshot_limit']:
        raise ValueError('initial writable snapshots exceed snapshot_limit')
    from .framework_tuning import create_entry
    entry = create_entry(function, arrays, kernel, schema, structure, outputs, workspace, grid=grid)
    if entry is not None:
        arrays, outputs, workspace = entry.arrays, entry.output_tree(), entry.workspace_array
        reference, input_reference = entry.tree(reference), entry.tree(input_reference)
    if any(type(a) is not np.ndarray for a in arrays.values()):
        raise TypeError('grid tuning requires CPU NumPy, PyTorch or DLPack buffers')
    from .runtime import Compiler
    from .target import Target
    if function.compiler is None: function.compiler = Compiler()
    compiler = function.compiler
    target = function.target or (function.pool.target if function.pool is not None else Target.host())
    if configurations is None:
        configurations = discover_configurations(function, kernel, compiler, target, settings, grid, arrays)
    if _search_space is not None:
        configurations = tuple({_json(c.to_dict()): c for c in _search_space[0]}.values())
    configs = _validate_search(configurations, rtol=rtol, atol=atol, environment=environment,
                               **{k: settings[k] for k in _SEARCH})
    if any(c.schedule.threads != 1 or (c.partition is not None and c.partition.vector_schedule.threads != 1)
           for c in configs):
        raise ValueError('grid tuning requires serial per-program schedules')
    policy = settings['policy']
    if policy is not None:
        if not isinstance(policy, ConfirmationPolicy): raise TypeError('expected ConfirmationPolicy')
        policy.validate_space(len(configs) if _search_space is None else len(_search_space[0]), settings['max_candidates'])
    prove_grid_shape(kernel, grid)
    paths = _argument_paths(schema)
    names = tuple(r.name for r in input_accesses(kernel) if r.write)
    modified = _modified_references(input_reference, names, paths)
    out = (entry.output_arrays if entry is not None else
           tuple(np.empty(grid + n.shape, n.dtype.numpy_name) for n in kernel.outputs)
           if outputs is None else _leaves(outputs, structure))
    refs = _result_references(reference, structure, modified, mutable=bool(names), grid=grid)
    state = GridTuningState(kernel, grid, arrays, out, refs, repetitions=settings['repetitions'],
        input_reference=modified,
        snapshot_limit=settings['snapshot_limit'])
    keys = settings['key_inputs']
    if type(keys) not in (tuple, list) or any(type(n) is not str for n in keys) or len(set(keys)) != len(keys):
        raise ValueError('key_inputs must name unique source scalar-array parameters')
    mapped = []
    for name in keys:
        matches = [key for key, (parameter, path) in paths.items()
                   if parameter == name and not path and key in {n.attr('name') for n in kernel.inputs}]
        if len(matches) != 1: raise ValueError('key_inputs must name used, unnested source scalar-array parameters')
        mapped.append(matches[0])
    scalar_keys = _input_keys(arrays, mapped)
    if any(np.shares_memory(arrays[name], a) for name in mapped for a in state.writable_arrays):
        raise ValueError('key inputs cannot be modified through writable aliases')
    references = tuple(a for rows in (*state.references.values(), *state.input_references.values()) for a in rows)
    storage = workspace_policy(workspace, arrays, (*out, *references), settings['workspace_limit'])
    if workspace is not None and (not workspace.flags.aligned or workspace.ctypes.data % 8):
        raise ValueError('grid tuning workspace must be eight-byte aligned')
    previous_pool = function.pool
    try:
        workers = (function.resources.workers if function.resources is not None else
                   len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1))
        pool = function._get_pool(min(count, workers))
        from .grid_workers import worker_alternatives
        configs, budgets = (worker_alternatives(configs, pool, count, automatic=automatic,
            reference_index=0 if policy is None else policy.reference_index)
            if _search_space is None else _search_space)
        if policy is not None: policy.validate_space(len(configs), settings['max_candidates'])
        context = _context(compiler, target, pool, kernel, arrays, out, environment, mapped)
        from .grid_budget import pool_storage
        context.update(grid=list(grid), arguments=schema, returns=structure,
            bindings=binding_layout((*arrays.values(), *out)), timing_scope='complete-source-grid-launch',
            grid_workspace_policy='active-slots' if pool_storage(pool).slot_workspace else 'per-program')
        if entry is not None:
            context.update(framework_entry=entry.metadata,
                entry_timing_scope='native-framework-kernel' if settings['objective'] == 'native'
                                   else 'prepared-source-framework-call')
        search = {k: v for k, v in settings.items() if k not in ('policy', 'key_inputs')}
        search.update(rtol=rtol, atol=atol, key_inputs=list(keys),
                      policy=None if policy is None else policy.to_dict())
        request = dict(context=context, configurations=[c.to_dict() for c in configs],
                       search=search, state_policy=state.report, workspace_policy=storage)
        request['worker_budgets'] = budgets
        # Freeze nested caller dictionaries before lookup, compilation or callbacks.
        import json
        request = json.loads(_json(request))
        from .grid_tuning_report import request_key
        key = request_key(request)

        def check():
            _check_context(context)
            if entry is not None: entry.check()
            state.check()
            if list(pool.cpus) != context['pool_cpus'] or pool.target != target:
                raise RuntimeError('pool placement or target changed during grid tuning')
            if _input_keys(arrays, mapped) != scalar_keys:
                raise RuntimeError('key input changed during grid tuning')
        check()
        result = _search(grid_function, kernel, schema, structure, arrays, out, workspace,
            configs, state, compiler, target, settings, rtol, atol, request, check,
            database.lookup(key) if database is not None else None, entry)
        if database is not None:
            record = database.publish(result.report) if not result.reused else database.lookup(key)
            if record is None: raise RuntimeError('grid tuning policy disappeared during restoration')
            if record.report != result.report:
                result.call.close()
                result = _search(grid_function, kernel, schema, structure, arrays, out, workspace,
                    configs, state, compiler, target, settings, rtol, atol, request, check, record, entry)
            result.cache_key, result.cache_digest = record.key, record.digest
        return result
    except BaseException:
        if previous_pool is None and function._owned_pool:
            function.pool.close()
            function.pool, function._owned_pool = None, False
        raise
    finally:
        if entry is not None: entry.restore(state)
        else: state.restore()


def _search(grid_function, kernel, schema, structure, arrays, outputs, workspace,
            configs, state, compiler, target, settings, rtol, atol, request, check, record, entry=None):
    from .grid_composition import build_grid_composition
    from .runtime import file_hash
    from .grid_tuning_report import validate_report, request_key
    function, grid = grid_function.function, grid_function.grid
    from .grid_workers import validate_budgets
    budgets = validate_budgets(request)
    count, start = math.prod(grid), time.perf_counter()
    expired = lambda: time.perf_counter() - start >= settings['max_seconds']
    policy = settings['policy']
    limit = settings['workspace_limit'] if workspace is None else workspace.nbytes
    if record is not None:
        report = validate_report(record.report)
        if record.key != request_key(request): raise ValueError('grid tuning context mismatch')
        order, allowed = [report['selected']], {report['selected']}
    else:
        order, allowed = prepare_search_order(None, len(configs), settings['max_candidates'],
            None if policy is None else policy.reference_index)
    rows = [dict(index=i, configuration=c.to_dict(), samples_ns=[], status='budget-skipped') for i, c in enumerate(configs)]
    for row, workers in zip(rows, budgets): row['workers'] = workers
    plans, sizes, preparations = {}, {}, {}
    program_inputs, program_outputs = _program_bindings(kernel, arrays, grid, outputs)
    for i in order:
        if i not in allowed or (record is None and expired()): continue
        config, row = configs[i], rows[i]
        notify(i, 'preflight')
        try:
            if config.partition is None:
                plan = compiler.inspect(kernel, schedule=config.schedule, backend=config.backend, target=target)
            else:
                plan = _composition_plan(config, compiler, kernel, target, SimpleNamespace(cpus=range(1)))
                if config.partition.reuse_preparations:
                    from .grid_preparation import inspect_grid_preparations
                    preparations[i] = inspect_grid_preparations(plan, program_inputs,
                        outputs=program_outputs, compiler=compiler,
                        bounded_lookahead=config.partition._bounded_preparation)
        except NotImplementedError as error:
            row.update(status='unsupported', reason=str(error))
            continue
        from .grid_budget import pool_storage
        slots = min(count, budgets[i]) if pool_storage(function.pool).slot_workspace else count
        size = (((preparations[i].workspace_bytes if i in preparations else plan.workspace_bytes) + 63) // 64 * 64) * slots
        row['workspace_bytes'] = size
        if size > limit:
            row['status'] = 'workspace-skipped'
            continue
        plans[i], sizes[i] = plan, size
    if workspace is None: workspace = np.empty(max(sizes.values(), default=0), 'u1')
    active = {}
    repetitions = settings['repetitions']
    timer = None
    if record is None and settings['objective'] == 'native':
        from .native_timing import NativeTimer
        timer = NativeTimer(compiler)

    def reset():
        if entry is not None: entry.reset(state)
        else: state.reset()

    def run_once(call, index, phase):
        notify(index, phase)
        reset()
        call()
        state.validate(1, rtol, atol)

    def measure(index):
        notify(index, 'measurement')
        call = active[index][1]
        reset()
        if timer is None:
            before = time.perf_counter_ns()
            for _ in range(repetitions): call()
            value = (time.perf_counter_ns() - before) / repetitions
        else:
            value = timer.measure(call, repetitions) if entry is None else entry.measure(timer, call, repetitions)
        if not math.isfinite(value) or value <= 0: raise RuntimeError('invalid grid timing result')
        state.validate(repetitions, rtol, atol)
        return value

    from .grid_equivalence import grid_execution_identity
    executables, equivalent = {}, {}
    for i in order:
        if i not in plans or (record is None and expired()): continue
        check()
        config, plan = configs[i], plans[i]
        notify(i, 'preparation')
        try:
            identity = _json(config.to_dict())
            if identity not in executables:
                executables[identity] = (compiler.build(kernel, schedule=config.schedule, backend=config.backend, target=target)
                    if config.partition is None else build_grid_composition(plan, compiler,
                        tuning_configuration=config, _preparation=preparations.get(i)))
            executable = executables[identity]
        except NotImplementedError as error:
            rows[i].update(status='unsupported', reason=str(error))
            continue
        if executable.workspace_bytes != (preparations[i].workspace_bytes if i in preparations else plan.workspace_bytes):
            raise RuntimeError('grid compilation disagrees with preflight')
        core = CompiledFunction(function, executable, schema, structure,
                                config.schedule if config.partition is None else None, config.backend)
        compiled = CompiledGrid(function, core, grid, max_internal_bytes=1 << 30, _workers=budgets[i])
        children = (tuple(dict.fromkeys(executable.execution_children)) if i in preparations else
                    _candidate_binaries(config, executable))
        rows[i]['binaries'] = [dict(path=str(child.library), sha256=file_hash(child.library)) for child in children]
        execution = grid_execution_identity(config, compiled, rows[i]['binaries'], entry=entry)
        if execution is not None:
            rows[i]['execution_identity'] = execution
            identity = _json(execution)
            if record is None and identity in equivalent:
                rows[i].update(status='binary-equivalent', equivalent_to=equivalent[identity])
                check()
                continue
            if record is not None and report['candidates'][i].get('execution_identity') not in (None, execution):
                raise ValueError('restored grid execution differs from measured contract')
        call = compiled._prepare_numpy(arrays, outputs=outputs, workspace=workspace)
        if entry is not None: call = entry.wrap_compiled(compiled, call)
        run_once(call, i, 'initial-check')
        if record is not None:
            reset()
            for _ in range(repetitions): call()
            state.validate(repetitions, rtol, atol)
        else:
            for _ in range(settings['warmups']): run_once(call, i, 'warmup')
        check()
        active[i] = compiled, call
        rows[i]['status'] = 'prepared'
        if execution is not None:
            equivalent[_json(execution)] = i
    if not active: raise RuntimeError('no grid tuning candidate fits the supported configuration and budget')
    if record is not None:
        selected = report['selected']
    else:
        active = dict(sorted(active.items()))
        if policy is not None and policy.reference_index not in active:
            raise RuntimeError('confirmation reference could not be prepared within the budget')
        samples, orders = paired_rounds(active, settings['rounds'], measure=measure,
                                       expired=expired, check_context=check)
        for i, values in samples.items():
            rows[i].update(status='measured', samples_ns=values, median_ns=statistics.median(values),
                           p95_ns=sorted(values)[math.ceil(len(values) * .95)-1])
        selected = min(active, key=lambda i: (rows[i]['median_ns'], i))
        confirmation = None
        if policy is not None:
            confirmation = dict(candidate_index=selected, reference_index=policy.reference_index,
                                samples_ns=dict(reference=[], candidate=[]), order=[])
            if selected != policy.reference_index:
                choices = dict(reference=policy.reference_index, candidate=selected)
                for iteration in range(policy.rounds):
                    if expired(): break
                    check()
                    current = confirmation_order(iteration)
                    for name in current: confirmation['samples_ns'][name].append(measure(choices[name]))
                    confirmation['order'].append(current)
                    check()
            summary = confirmation_summary(**confirmation['samples_ns'], policy=policy)
            confirmation.update(summary=summary, status='same-as-reference' if selected == policy.reference_index
                                else 'complete' if summary['complete'] else 'budget-exhausted')
            if not summary['accepted']: selected = policy.reference_index
        report = dict(format='aks-grid-tuning', version=1, request=request,
            timing=_timing(settings['objective']), candidates=rows, selected=selected,
            order=orders, order_scheme='adjacent-reverse-v1', rounds_completed=len(orders), retained_workspace_bytes=workspace.nbytes,
            elapsed_seconds=time.perf_counter()-start, release_accepted=False,
            automatic_policy_changed=False)
        if timer is not None: report['native_timer'] = timer.evidence
        if confirmation is not None: report['confirmation'] = confirmation
        validate_report(report)
    compiled, call = active[selected]
    run_once(call, selected, 'final-check')
    check()
    chosen = TuningResult(call, configs[selected], report, reused=record is not None,
                          executable=compiled.core.executable)
    prepared = call.prepared if entry is not None else PreparedGrid(call, structure, compiled=compiled)
    return SourceTuningResult(chosen, compiled, prepared)
