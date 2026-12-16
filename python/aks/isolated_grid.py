"""Data-only source-grid transport through the existing isolated supervisor."""
from dataclasses import asdict
import inspect
import json
import math
import os
import sys
import threading
from types import SimpleNamespace

import numpy as np

from .jit import JITFunction
from .tuning import TuningConfig, _json


def source_record(function, kernel, schema, returns, grid):
    from .function_bundle import _static
    from .source_memory import is_buffer_annotation
    parameters = []
    for p in function.definition.signature.parameters.values():
        if p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            raise ValueError('isolated grids require fixed source parameters')
        row = dict(name=p.name, kind=p.kind.name)
        if is_buffer_annotation(p.annotation, getattr(function.definition, 'function', None)):
            row['reference'] = True
        if p.default is not p.empty: row['default'] = _static(p.default)
        parameters.append(row)
    return json.loads(_json(dict(name=function.__name__, parameters=parameters,
        kernel=kernel.to_dict(), arguments=schema, returns=returns, grid=grid,
        backend=function.backend, schedule=None if function.schedule is None else function.schedule.to_dict(),
        block_policy=None if getattr(function, 'policy', None) is None else function.policy.to_dict())))


class FrozenGridOwner:
    """Reuse source binding and ownership checks without serializing Python code."""
    _bind = JITFunction._bind
    _borrow = JITFunction._borrow
    _get_pool = JITFunction._get_pool

    def __init__(self, record, compiler, target, pool):
        from .block_policy import BlockPolicy
        self.policy = BlockPolicy(**record['block_policy']) if record.get('block_policy') is not None else None
        from .function_bundle import _schema, _value, _returns
        from .source_memory import Buffer
        from .ir import Kernel
        from .schedule import Schedule
        parameters = []
        for row in record['parameters']:
            default = _value(_schema(row['default'])) if 'default' in row else inspect.Parameter.empty
            parameters.append(inspect.Parameter(row['name'], getattr(inspect.Parameter, row['kind']),
                default=default, annotation=Buffer if row.get('reference') else inspect.Parameter.empty))
        self.definition = SimpleNamespace(signature=inspect.Signature(parameters))
        tensors = {}
        self.schema = tuple((name, _schema(value, tensors)) for name, value in record['arguments'])
        self.structure, count = _returns(record['returns'])
        self.kernel = Kernel.from_json(_json(record['kernel']))
        if count != len(self.kernel.outputs): raise ValueError('frozen grid output schema differs')
        self.__name__ = record['name']
        self.compiler, self.target, self.pool = compiler, target, pool
        self.backend = record['backend']
        self.schedule = None if record['schedule'] is None else Schedule(**record['schedule'])
        self._pid, self._lock = os.getpid(), threading.RLock()
        self._closed, self._owned_pool, self._dlpack_runtime = False, False, None

    def _trace_bound(self, bound):
        return self.kernel, self.structure

    def arguments(self, arrays):
        from .function_bundle import _value
        index = 0
        def decode(schema):
            nonlocal index
            tag = schema[0]
            if tag in ('tensor', 'buffer'):
                value = arrays['_aks_arg_' + str(index)]
                index += 1
                return value
            if tag in ('tuple', 'list'):
                children = [decode(v) for v in schema[1]]
                return tuple(children) if tag == 'tuple' else children
            return _value(schema)
        return inspect.BoundArguments(self.definition.signature,
            {name: decode(schema) for name, schema in self.schema})


def tune_grid_isolated(grid_function, args, kwargs, *, directory, reference, rtol, atol,
                       environment, configurations, input_reference, outputs, workspace,
                       cpus, max_seconds, tuning):
    from .runtime import Compiler, Toolchain
    from .target import Target
    from .pool import validate_cpus
    from .grid_context import grid_scope
    from .grid_memory import prove_grid_shape
    from .grid_tuning import _DEFAULTS
    from .tuning_selection import ConfirmationPolicy
    from .isolated_tuning import _SCOPE, _run_request
    if sys.platform != 'linux':
        raise NotImplementedError('isolated tuning requires Linux process-group supervision')
    if type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('max_seconds must be finite and positive')
    if not isinstance(environment, dict) or not environment or _SCOPE in environment:
        raise ValueError('record a nonempty environment without reserved isolated context')
    if tuning is not None and type(tuning) is not dict: raise TypeError('tuning must be a dictionary')
    options = dict(tuning or {})
    if set(options) - (set(_DEFAULTS) - {'max_seconds'}):
        raise ValueError('unknown or isolated-owned grid tuning option')
    if options.get('policy') is not None:
        if type(options['policy']) is not ConfirmationPolicy: raise TypeError('invalid isolated policy')
        options['policy'] = asdict(options['policy'])
    configs = None if configurations is None else tuple(configurations)
    if configs is not None and (not configs or any(type(c) is not TuningConfig for c in configs)):
        raise TypeError('isolated grid requires TuningConfig candidates')
    function = grid_function.function
    bound, arrays, schema = function._bind(args, kwargs)
    grid = grid_function._resolve(schema)
    if not math.prod(grid): raise ValueError('empty grids cannot be tuned')
    if function.compiler is None: function.compiler = Compiler()
    compiler = function.compiler
    if type(compiler) is not Compiler or type(compiler.toolchain) is not Toolchain:
        raise TypeError('isolated tuning requires the built-in Compiler and Toolchain')
    if any(type(a) is not np.ndarray for a in arrays.values()):
        raise TypeError('isolated grid snapshots require plain NumPy inputs')
    with grid_scope(grid): kernel, structure = function._trace_bound(bound)
    prove_grid_shape(kernel, grid)
    source = source_record(function, kernel, schema, structure, grid)
    affinity = sorted(os.sched_getaffinity(0))
    if cpus is None and function.pool is not None:
        with function.pool._borrow(): cpus = function.pool.cpus
    cpus = None if cpus is None else tuple(cpus)
    cpus = validate_cpus(1 if cpus is None else len(cpus), cpus, affinity)
    target = function.target or (function.pool.target if function.pool is not None else Target.host())
    if target != Target.host(): raise ValueError('isolated tuning requires the observed host target')
    request = dict(version=1, kind='grid', source=source,
        configurations=None if configs is None else [c.to_dict() for c in configs],
        toolchain=asdict(compiler.toolchain), compiler_identity=compiler.identity,
        target=target.to_dict(), cpus=cpus, affinity=affinity, needs_pool=True,
        rtol=rtol, atol=atol, environment=environment, max_seconds=max_seconds, tuning=options)
    return _run_request(request, dict(inputs=arrays, outputs=outputs, workspace=workspace,
        reference=reference, input_reference=input_reference), directory)


def run_worker(work, request, attempt, compiler, target, data, options):
    from . import isolated_tuning as isolated
    from .grid_tuning import tune_grid, discover_configurations, _DEFAULTS
    from .grid_workers import worker_alternatives
    from .source_grid import GridFunction
    from .pool import NativePool
    from .runtime import file_hash
    from .isolated_recovery import search_contract, surviving_candidates
    from .tuning_progress import observe
    environment = dict(caller_environment=request['environment'], memory='private-copy-worker-first-touch')
    scope = dict(version=1, memory='private-copy-worker-first-touch',
        request_sha256=file_hash(work/'request.json'), caller_numa_placement_preserved=False)
    environment[isolated._SCOPE] = scope
    with NativePool(len(request['cpus']), cpus=request['cpus'], compiler=compiler) as pool:
        fn = FrozenGridOwner(request['source'], compiler, target, pool)
        grid = tuple(request['source']['grid'])
        arguments = fn.arguments(data.pop('inputs'))
        if (work/'search.json').is_file():
            contract = json.loads((work/'search.json').read_text())
        else:
            isolated._write(work/'progress.json', dict(candidate=None, phase='discovery'))
            automatic = request['configurations'] is None and fn.schedule is None
            _, discovery_arrays, _ = fn._bind(arguments.args, arguments.kwargs)
            configs = (discover_configurations(fn, fn.kernel, compiler, target,
                {**_DEFAULTS, **options}, grid, discovery_arrays) if request['configurations'] is None else
                tuple(TuningConfig.from_dict(c) for c in request['configurations']))
            policy = options.get('policy')
            configs, budgets = worker_alternatives(configs, pool, math.prod(grid), automatic=automatic,
                reference_index=0 if policy is None else policy.reference_index)
            contract = search_contract(configs, options, request['max_seconds'])
            contract['worker_budgets'] = budgets
            isolated._write(work/'search.json', contract)
        configs, indices, options = surviving_candidates(contract, attempt['excluded'], options)
        # Grid search starts in natural order; removing allowed indices preserves
        # the original prefix budget. Confirmation ordering is applied by tune_grid.
        options.pop('search_order', None)
        budgets = [contract['worker_budgets'][i] for i in indices]
        scope.update(recovery=attempt['recovery'], original_indices=indices)
        sequence = 0
        def progress(event):
            nonlocal sequence
            sequence += 1
            isolated._write(work/'progress.json', dict(event, candidate=indices[event['candidate']],
                sequence=sequence, phase_seconds=contract['phase_seconds']))
        options['max_seconds'] = attempt['remaining']
        with observe(progress):
            result = tune_grid(GridFunction(fn, grid), arguments.args, arguments.kwargs,
                configurations=configs, rtol=request['rtol'], atol=request['atol'],
                environment=environment, database=None, tuning=options,
                _search_space=(configs, budgets), **data)
        isolated._write(work/'progress.json', dict(candidate=None, phase='export'))
        result.save(work/'tuning.json')
        with result.call as call:
            call.export(work/'bundle')
    isolated._write(work/'result.json', dict(status='passed', bundle_kind='function',
        bindings=None, original_indices=indices))
