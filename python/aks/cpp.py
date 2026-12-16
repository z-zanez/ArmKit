"""Build-time DSL entry for native C++ applications (no Python at deployment)."""
import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile


def read_spec(path):
    from .bundle import _json
    from .types import DType, TensorType
    data = _json(Path(path))
    if not isinstance(data, dict) or set(data) - {'arguments', 'workers', 'backend', 'target', 'schedule', 'grid', 'cache_bytes', 'performance_profile', 'host_only', 'output_layout'}:
        raise ValueError('unknown compilation specification fields')
    layout = data.get('output_layout', 'contiguous')
    if layout not in ('contiguous', 'strided'):
        raise ValueError('output_layout must be contiguous or strided')
    if layout == 'strided':
        if 'grid' in data:
            raise ValueError('source grid exports require contiguous stacked outputs')
        if data.get('schedule', {}).get('output_layout', 'strided') != 'strided':
            raise ValueError('requested strided outputs conflict with the explicit schedule')
    args = data.get('arguments')
    if 'host_only' in data and type(data['host_only']) is not bool:
        raise ValueError('host_only must be a boolean')
    if not isinstance(args, dict): raise ValueError('arguments must be a named mapping')
    def value(v):
        if isinstance(v, dict):
            if set(v) != {'shape', 'dtype'} or not isinstance(v['shape'], list):
                raise ValueError('tensor arguments require shape and dtype')
            if any(type(n) is not int or n < 0 for n in v['shape']):
                raise ValueError('tensor shapes must be concrete nonnegative integers')
            return TensorType(tuple(v['shape']), DType(v['dtype']))
        if type(v) is list: return [value(x) for x in v]
        if v is None or type(v) in (bool, int, float, str): return v
        raise ValueError('unsupported static argument')
    workers = data.get('workers', 1)
    if type(workers) is not int or not 1 <= workers < 2**31:
        raise ValueError('workers must be a positive INT32 budget')
    backend = data.get('backend', 'llvm')
    if backend not in ('llvm', 'c'): raise ValueError('backend must be llvm or c')
    cache = data.get('cache_bytes')
    if cache is not None and (type(cache) is not int or cache <= 0):
        raise ValueError('cache_bytes must be a positive private-cache budget or null')
    if 'grid' in data:
        from .grid_context import validate_grid
        grid = data['grid']
        if isinstance(grid, str):
            if not re.fullmatch(r'[A-Za-z_]\w*', grid):
                raise ValueError('grid callback must name a function in the source module')
        else:
            validate_grid(tuple(grid) if type(grid) is list else grid)
    return data, {k: value(v) for k, v in args.items()}


def _resources(data, compiler):
    from .resources import ExecutionResources, host_domain
    from .target import Target
    from .performance_profile import bundled_profile, for_resources
    if 'target' in data:
        target, cache, profiles = Target(**data['target']), None, ()
    else:
        host, _ = host_domain()
        target, cache, profiles = host.target, host.cache_bytes, host.performance_profiles
    if 'performance_profile' in data:
        profile = bundled_profile(data['performance_profile'])
        profiles = (profile,)
        cache = profile.data['context']['cache_bytes']
    resources = ExecutionResources(target, data.get('workers', 1), data.get('cache_bytes', cache), profiles)
    if 'performance_profile' in data and for_resources(resources, data.get('backend', 'llvm'), compiler,
                                                       include_panel_only=True) is None:
        raise ValueError('performance profile is incompatible with compilation resources or compiler')
    return resources


def _planning_metadata(fn):
    from .performance_profile import for_resources
    profile = for_resources(fn.resources, fn.backend, fn.compiler, include_panel_only=True)
    return dict(resources=fn.resources.to_dict(),
                performance_profile=None if profile is None else profile.digest,
                selection=getattr(fn, '_logical_cost_report', None))


_SDK_HEADERS = {
    "armkit_native.f90": "armkit/armkit_native.f90",
    'runtime.hpp': 'armkit/runtime.hpp', 'deployment.h': 'aks/deployment.h',
    'pool.h': 'aks/pool.h', 'prefix.h': 'aks/prefix.h', 'choice.h': 'aks/choice.h',
    'grid_deployment.h': 'aks/grid_deployment.h',
}


def sdk(destination):
    """Materialize headers only; safe on a non-Arm configure host."""
    destination = Path(destination)
    native = Path(__file__).parent / 'native'
    for source, relative in _SDK_HEADERS.items():
        path = destination / 'include' / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        content = (native / source).read_bytes()
        if not path.exists() or path.read_bytes() != content: path.write_bytes(content)
    return destination


def _load(source, entry, *, include_module=False):
    if not re.fullmatch(r'[A-Za-z_]\w*', entry): raise ValueError('entry must be a Python identifier')
    name = '_armkit_build_' + hashlib.sha256(str(source).encode()).hexdigest()[:20]
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    # Trusted project code, as with CMake/Python build scripts. Imports are
    # tracked in the dependency file; this is not a sandbox for untrusted DSL.
    sys.modules[name] = module
    sys.path.insert(0, str(source.parent))
    try: spec.loader.exec_module(module)
    finally: sys.path.pop(0)
    result = getattr(module, entry)
    return (result, module) if include_module else result


def _input_paths(schema):
    paths = []
    def walk(path, item):
        if item[0] in ('tensor', 'buffer'): paths.append(path)
        elif item[0] in ('tuple', 'list'):
            for i, child in enumerate(item[1]): walk(f'{path}[{i}]', child)
    for name, item in schema: walk(name, item)
    return {f'_aks_arg_{i}': path for i, path in enumerate(paths)}


def compile_native(source, entry, specification, destination, *, compiler=None, worker=False):
    """Compile named concrete DSL arguments, without allocating sample tensors.

    Native ABI coverage is checked before publication. Source grids retain the
    complete execution plan, including standalone SME/SVE compositions.
    """
    from .jit import JITFunction
    from .runtime import Compiler, file_hash
    from .schedule import Schedule
    from .compiler_pipeline import plan_source
    from .bundle import export_bundle
    from .native_deployment import export_native_bundle
    source, specification = Path(source).resolve(), Path(specification).resolve()
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
    data, arguments = read_spec(specification)
    host_only = data.get('host_only', False)
    if worker and 'grid' not in data:
        raise ValueError('a worker export requires a launch grid')
    function, module = _load(source, entry, include_module=True)
    if isinstance(function, JITFunction):
        # Entry-level policies are preserved; the build specification owns the
        # target/backend/worker budget, and can explicitly override a schedule.
        policy, default_schedule = function.policy, function.schedule
        function = function.definition
    else: policy, default_schedule = None, None
    schedule = Schedule(**data['schedule']) if 'schedule' in data else default_schedule
    workers = data.get('workers', 1)
    grid = data.get('grid')
    if isinstance(grid, str):
        grid = getattr(module, grid, None)
        if not callable(grid): raise ValueError('grid callback must be callable')
    elif type(grid) is list:
        grid = tuple(grid)
    if schedule is not None and schedule.threads != (1 if 'grid' in data else workers):
        raise ValueError('grid programs require serial schedules' if 'grid' in data
                         else 'explicit schedule threads must equal workers')
    compiler = compiler or Compiler()
    resources = _resources(data, compiler)
    target = resources.target
    from .compilation_reuse import compilation_scope
    with JITFunction(function, compiler=compiler, resources=resources,
                     backend=data.get('backend', 'llvm'), schedule=schedule, policy=policy) as fn, \
         compilation_scope(compiler, lowering=True, resources=fn.resources):
        if 'grid' in data:
            if worker:
                return fn[grid].export_worker(destination, **arguments)
            return _compile_grid(fn, grid, arguments, source, entry, specification, destination,
                                 host_only=host_only)
        # Bind automatic source dimensions using the same execution budget
        # that will reach matrix/task planning. No pool or sample arrays are
        # needed during a metadata-only C++ build.
        bound, _, schema = fn._bind_artifact((), arguments)
        graph, returns = fn._trace_bound(bound)
        schedule, composition = plan_source(graph, compiler, target, fn.backend, schedule,
            workers=workers, allow_host_queries=False, policy=policy, resources=fn.resources)
        strided = data.get('output_layout') == 'strided'
        if strided and composition is None:
            schedule = replace(schedule, output_layout='strided')
        elif strided:
            # Only producers of public outputs need the new store contract.
            outputs = set(composition.output_ids)
            stages = tuple(replace(stage, schedule=replace(stage.schedule, output_layout='strided'))
                           if outputs.intersection(stage.outputs) else stage
                           for stage in composition.stages)
            if stages != composition.stages:
                schedules = tuple(s.schedule for s in stages)
                estimate = compiler.inspect_group(composition.group, schedules=schedules,
                    backend=fn.backend, target=target, workers=composition.estimate.workers)
                composition = replace(composition, stages=stages, estimate=estimate)
        if composition is not None:
            from .native_composition import export_native_composition
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.armkit-composition-', dir=destination.parent) as temp:
                root = export_native_composition(composition, Path(temp)/'native', compiler=compiler,
                                                 host_only=host_only)
                if strided:
                    _check_strided_export(root)
                sdk(root)
                paths = _input_paths(schema)
                interface = dict(version=1, kind='composition', entry=entry, source_sha256=file_hash(source),
                    specification_sha256=file_hash(specification), backend=fn.backend,
                    arguments=schema, returns=returns, inputs=[paths[n.attr('name')] for n in composition.kernel.inputs],
                    outputs=[dict(shape=list(n.shape),dtype=n.dtype.value) for n in composition.kernel.outputs],
                    scope='single-numa', workers=composition.estimate.workers)
                interface['planning'] = _planning_metadata(fn)
                if host_only: interface['host_only'] = True
                (root/'interface.json').write_text(json.dumps(interface,indent=2)+'\n')
                if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
                os.rename(root,destination)
            return destination
        artifact = compiler.compile(graph, backend=fn.backend, schedule=schedule, target=target)
        from .choice_artifact import ChoiceArtifact
        if fn.schedule is None and schedule.threads == 1:
            from .layout_variants import with_layout_choice
            artifact = with_layout_choice(artifact, compiler=compiler, target=target, backend=fn.backend)
        choice = type(artifact) is ChoiceArtifact
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.armkit-build-', dir=destination.parent) as temp:
            temp = Path(temp)
            if choice:
                from .native_choice import export_native_choice
                artifact.export(temp/'operator')
                export_native_choice(temp/'operator', temp/'native', compiler=compiler)
            else:
                export_bundle(artifact, temp/'operator')
                export_native_bundle(temp/'operator', temp/'native', compiler=compiler,
                                     **({'host_only': True} if host_only else {}))
            root = temp/'native'
            if strided:
                _check_strided_export(root, choice=choice)
            sdk(root)
            paths = _input_paths(schema)
            interface = dict(version=1, entry=entry, source_sha256=file_hash(source),
                specification_sha256=file_hash(specification), backend=fn.backend,
                arguments=schema, returns=returns,
                inputs=[paths[n.attr('name')] for n in graph.inputs],
                outputs=[dict(shape=list(n.shape), dtype=n.dtype.value) for n in graph.outputs],
                scope='single-numa', workers=schedule.threads if schedule.threads > 1 else 0)
            if choice: interface['kind'] = 'choice'
            if host_only: interface['host_only'] = True
            interface['planning'] = _planning_metadata(fn)
            (root/'interface.json').write_text(json.dumps(interface, indent=2)+'\n')
            if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
            os.rename(root, destination)
    return destination

def _check_strided_export(root, *, choice=False):
    runtime = root/'runtime'
    if choice:
        plans = json.loads((runtime/'choice_plan.json').read_text())['plans']
    else:
        plans = [json.loads((runtime/'native_plan.json').read_text())]
    if not all(p['strided_outputs'] for p in plans):
        raise ValueError('compiled operator does not support the requested strided outputs')


def _compile_grid(fn, grid, arguments, source, entry, specification, destination, *, host_only=False):
    from .native_grid_export import export_native_grid
    from .runtime import file_hash
    launch = fn[grid]
    artifact = launch._compile_host_artifact(arguments) if host_only else launch.compile_artifact(**arguments)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.armkit-grid-', dir=destination.parent) as temporary:
        temporary = Path(temporary)
        if host_only:
            from .function_bundle import FunctionBundle, export_function
            path = export_function(artifact, temporary/'function', _host_grid=True)
            bundle = FunctionBundle(path, _host_grid=True)
        else:
            bundle = artifact.export(temporary/'function')
        options = {}
        if (artifact.core.schedule is not None and artifact._shared is None
                and math.prod(artifact.grid) > fn.resources.workers):
            from .worker_range import compile_worker
            options['partition'] = compile_worker(artifact, managed=True)
        root = export_native_grid(bundle, temporary/'native', compiler=fn.compiler, host_only=host_only, **options)
        spec = json.loads((root/'runtime/grid_plan.json').read_text())
        sdk(root)
        paths = _input_paths(artifact.core.argument_schema)
        interface = dict(version=1, kind='grid', entry=entry,
            source_sha256=file_hash(source), specification_sha256=file_hash(specification),
            backend=fn.backend, arguments=artifact.core.argument_schema,
            returns=artifact.core.output_schema,
            inputs=[paths[name] for name in spec['input_names']],
            outputs=[dict(shape=v['shape'], dtype=v['dtype']) for v in spec['template']['outputs']],
            grid=list(artifact.grid), scope='single-numa', workers=spec['workers'])
        if host_only:
            interface['host_only'] = True
        interface['planning'] = _planning_metadata(fn)
        (root/'interface.json').write_text(json.dumps(interface, indent=2)+'\n')
        if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
        os.rename(root, destination)
    return destination


def _atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try: os.replace(temporary, path)
    finally: temporary.unlink(missing_ok=True)


def _dependencies(source, specification):
    files = {Path(source).resolve(), Path(specification).resolve(), Path(__file__).resolve()}
    for module in tuple(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if name and Path(name).suffix in ('.py', '.so') and Path(name).is_file():
            files.add(Path(name).resolve())
    files.update((Path(__file__).parent/'native').glob('*'))
    files.update((Path(__file__).parent/'profiles').glob('*.json'))
    return sorted(p for p in files if p.is_file())


def _dep_escape(value):
    return str(value).replace('\\', '\\\\').replace('$', '$$').replace('#', '\\#').replace(' ', '\\ ').replace(':', '\\:')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='armkitc', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('cmake-dir')
    headers = commands.add_parser('sdk')
    headers.add_argument('--output', required=True)
    headers.add_argument('--print-inputs', action='store_true')
    build = commands.add_parser('compile')
    worker = commands.add_parser('worker', help='export a linkable single-stage grid worker')
    for command in (build, worker):
        command.add_argument('source')
        command.add_argument('--entry', required=True)
        command.add_argument('--spec', required=True)
    worker.add_argument('--output', required=True, help='new worker export directory')
    mode = build.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', help='new immutable deployment directory')
    mode.add_argument('--build-root', help='CMake-owned directory for immutable build generations')
    build.add_argument('--header')
    build.add_argument('--name', default='operator')
    build.add_argument('--depfile')
    args = parser.parse_args(argv)
    if args.command == 'cmake-dir':
        print(Path(__file__).parent/'cmake'); return 0
    if args.command == 'sdk':
        sdk(args.output)
        if args.print_inputs:
            native = Path(__file__).resolve().parent / 'native'
            print('\n'.join(str(native / name) for name in _SDK_HEADERS))
        return 0
    if args.command == 'worker':
        try:
            print(compile_native(args.source, args.entry, args.spec, args.output, worker=True))
            return 0
        except (ValueError, TypeError, OSError, RuntimeError, NotImplementedError) as error:
            print(f'armkitc: {error}', file=sys.stderr)
            return 1
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', args.name): parser.error('name must be a C++ identifier')
    if args.build_root and not args.header: parser.error('--build-root requires --header')
    if args.depfile and not args.header: parser.error('--depfile requires --header')
    try:
        if args.build_root:
            root = Path(args.build_root).absolute()/'objects'
            root.mkdir(parents=True, exist_ok=True)
            # Never replace a directory that an existing process may have
            # mapped. A failed rebuild leaves the previous generated header.
            with tempfile.TemporaryDirectory(prefix='build-', dir=root) as temp:
                candidate = Path(temp)/'bundle'
                compile_native(args.source, args.entry, args.spec, candidate)
                output = root/('bundle-'+Path(temp).name.removeprefix('build-'))
                os.rename(candidate, output)
        else:
            output = compile_native(args.source, args.entry, args.spec, args.output)
        if args.depfile:
            deps = _dependencies(args.source, args.spec)
            _atomic_text(args.depfile, _dep_escape(Path(args.header).absolute())+': '+
                         ' '.join(_dep_escape(p) for p in deps)+'\n')
        if args.header:
            interface = json.loads((output/'interface.json').read_text())
            _atomic_text(args.header, '#pragma once\n#include <array>\n#include <armkit/runtime.hpp>\n'
                'namespace armkit::generated {\ninline constexpr const char* '+args.name+
                '_bundle = '+json.dumps(str(output))+';\n'+
                'inline constexpr std::array<const char*, '+str(len(interface['inputs']))+'> '+args.name+'_inputs = {'+
                ','.join(json.dumps(p) for p in interface['inputs'])+'};\n}\n')
        print(output)
        return 0
    except (ValueError, TypeError, OSError, RuntimeError, NotImplementedError) as error:
        print(f'armkitc: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__': raise SystemExit(main())
