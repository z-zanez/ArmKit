"""Source calling conventions over the existing measured-search engine."""

from collections.abc import Mapping
import inspect

import numpy as np

from .access import input_accesses
from .jit import CompiledFunction, PreparedFunction
from .tuning import TuningConfig, TuningResult, _json, tune


_SOURCE_KEY = 'aks_source_function'
_BOUND = {'kernel', 'inputs', 'configurations', 'compiler', 'reference', 'rtol', 'atol',
          'environment', 'outputs', 'pool', 'target', 'workspace', 'input_reference', '_entry'}


def _leaves(value, schema):
    if schema is None:
        if type(value) is not np.ndarray: raise TypeError('source tuning requires plain NumPy arrays')
        return (value,)
    tag, children = schema
    if type(value).__name__ != tag or len(value) != len(children):
        raise ValueError('reference/output containers must match source return structure')
    return tuple(a for child, structure in zip(value, children) for a in _leaves(child, structure))


def _result_references(reference, structure, modified, *, mutable, grid=()):
    if structure == ('none', ()):
        if reference is not None:
            raise ValueError('no-result source tuning requires reference=None; use input_reference for writes')
        if mutable and not isinstance(modified, Mapping):
            raise ValueError('no-result mutable tuning requires input_reference by execution count')
        # Keep the internal completion output checked without exposing it as a
        # source result. The existing state protocol validates counts and writes.
        completion = (np.zeros(grid, dtype='i4'),)
        return {count: completion for count in modified} if mutable else completion
    return ({count: _leaves(value, structure) for count, value in reference.items()}
            if (mutable or grid) and isinstance(reference, Mapping) else _leaves(reference, structure))


def _argument_paths(schema):
    paths = {}
    def visit(item, parameter, path):
        if item[0] in ('tensor', 'buffer'):
            paths['_aks_arg_'+str(len(paths))] = (parameter, path)
        elif item[0] in ('tuple', 'list'):
            for index, child in enumerate(item[1]): visit(child, parameter, (*path, index))
    for parameter, item in schema: visit(item, parameter, ())
    return paths


def _modified_references(reference, names, paths):
    if reference is None: return None
    if not isinstance(reference, Mapping): raise ValueError('input_reference requires execution-count entries')
    parameters = {paths[name][0] for name in names}
    result = {}
    for count, row in reference.items():
        if not isinstance(row, Mapping) or set(row) != parameters:
            raise ValueError('input_reference must name exactly the modified source parameters')
        converted = {}
        for name in names:
            parameter, path = paths[name]
            value = row[parameter]
            for index in path:
                if type(value) not in (tuple, list) or len(value) <= index:
                    raise ValueError('input_reference container differs from source parameter')
                value = value[index]
            if type(value) is not np.ndarray:
                raise TypeError('modified-input references require NumPy arrays')
            converted[name] = value
        result[count] = converted
    return result


class SourceTuningResult(TuningResult):
    """A selected source specialization and its already-bound measured native call."""
    def __init__(self, selected, compiled, call):
        super().__init__(call, selected.configuration, selected.report,
                         reused=selected.reused, executable=selected.executable)
        self.compiled = compiled
        for name in ('cache_key', 'cache_digest'):
            if hasattr(selected, name): setattr(self, name, getattr(selected, name))


def tune_source(function, args, kwargs, *, reference, rtol, atol, environment,
                configurations, input_reference, outputs, workspace, database, tuning):
    if not isinstance(environment, dict) or not environment or _SOURCE_KEY in environment:
        raise ValueError('record a nonempty environment without the reserved source context key')
    if tuning is not None and not isinstance(tuning, dict): raise TypeError('tuning options must be a dictionary')
    options = dict(tuning or {})
    allowed = set(inspect.signature(tune).parameters) - _BOUND
    if set(options) - allowed: raise ValueError('unknown or source-owned tuning options: '+str(sorted(set(options)-allowed)))
    bound, arrays, schema = function._bind(args, kwargs)
    kernel, structure = function._trace_bound(bound)
    from .framework_tuning import create_entry
    entry = create_entry(function, arrays, kernel, schema, structure, outputs, workspace)
    if entry is not None:
        arrays, outputs, workspace = entry.arrays, entry.output_tree(), entry.workspace_array
        reference, input_reference = entry.tree(reference), entry.tree(input_reference)
    if any(type(array) is not np.ndarray for array in arrays.values()):
        raise TypeError('source tuning requires CPU NumPy, PyTorch or DLPack buffers')
    paths = _argument_paths(schema)
    inputs = {n.attr('name'): arrays[n.attr('name')] for n in kernel.inputs}
    names = tuple(r.name for r in input_accesses(kernel) if r.write)
    modified = _modified_references(input_reference, names, paths)
    refs = _result_references(reference, structure, modified, mutable=bool(names))
    out = (entry.output_arrays if entry is not None else
           None if outputs is None else _leaves(outputs, structure))
    source_keys = options.get('key_inputs', ())
    if type(source_keys) not in (tuple, list) or any(type(name) is not str for name in source_keys):
        raise ValueError('key_inputs must name source scalar-array parameters')
    key_names = {}
    for name in source_keys:
        matches = [key for key, (parameter, path) in paths.items() if parameter == name and not path and key in inputs]
        if len(matches) != 1: raise ValueError('key_inputs must name used, unnested source scalar-array parameters')
        key_names[name] = matches[0]
    options['key_inputs'] = tuple(key_names[name] for name in source_keys)
    environment = dict(environment)
    environment[_SOURCE_KEY] = dict(arguments=schema, returns=structure,
        timing_scope='prepared-native-call', modified_parameters=sorted({paths[n][0] for n in names}))
    if entry is not None:
        environment[_SOURCE_KEY].update(framework_entry=entry.metadata,
            timing_scope='native-framework-kernel' if options.get('objective') == 'native' else 'prepared-source-framework-call')
    _json(environment)
    from .runtime import Compiler
    from .target import Target
    if function.compiler is None: function.compiler = Compiler()
    target = function.target or (function.pool.target if function.pool is not None else Target.host())
    if configurations is None:
        if function.schedule is not None:
            configurations = (TuningConfig(function.schedule, function.backend),)
        else:
            from .auto_schedule import _source_schedule_plan, _composition_alternatives
            from types import SimpleNamespace
            plan = _source_schedule_plan(kernel, compiler=function.compiler, target=target,
                backend=function.backend, threads=1 if function.pool is None else len(function.pool.cpus),
                output_layout='strided' if out is not None and any(not a.flags.c_contiguous for a in out) else 'contiguous',
                workspace_limit=options.get('workspace_limit', 1 << 30))
            # This pure planner uses only worker count; allocate an owned pool
            # later only if the eligible candidates actually require one.
            budget = function.pool if function.pool is not None else SimpleNamespace(cpus=range(1))
            plan = _composition_alternatives(plan, kernel, function.compiler, target, budget, inputs, out)
            configurations = plan.configurations
            environment[_SOURCE_KEY]['schedule_discovery'] = plan.report
    configs = tuple(configurations)
    if not configs or any(not isinstance(c, TuningConfig) for c in configs):
        raise ValueError('nonempty TuningConfig sequence required')
    previous_pool = function.pool
    try:
        if any(c.partition is not None or c.schedule.threads > 1 for c in configs) and function.pool is None:
            workers = {c.schedule.threads for c in configs if c.schedule.threads > 1}
            function._get_pool(max(workers, default=1))
        common = dict(compiler=function.compiler, reference=refs, input_reference=modified,
            rtol=rtol, atol=atol, environment=environment, outputs=out, workspace=workspace,
            pool=function.pool, target=target, **options)
        if entry is not None: common['_entry'] = entry
        if database is None: selected = tune(kernel, inputs, configs, **common)
        else:
            from .tuning_database import tune_cached
            selected = tune_cached(kernel, inputs, configs, database=database, **common)
        if entry is not None:
            call = selected.call.prepared
            return SourceTuningResult(selected, call.compiled, call)
        config = selected.configuration
        compiled = CompiledFunction(function, selected.executable, schema, structure,
            None if config.partition is not None else config.schedule, config.backend)
        bindings = () if config.partition is None else tuple(inputs.items()) + tuple(
            ('_aks_output_'+str(i), a) for i, a in enumerate(selected.call.outputs))
        call = PreparedFunction(selected.call, structure, bindings, compiled)
        return SourceTuningResult(selected, compiled, call)
    except BaseException:
        if previous_pool is None and function._owned_pool:
            function.pool.close()
            function.pool, function._owned_pool = None, False
        raise
