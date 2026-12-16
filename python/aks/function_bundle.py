"""Compiler-free source calling conventions over existing native bundles.

Only validated data is serialized, never Python code or tensor contents.
Bundles contain native code and must still come from a trusted source.
"""

from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace

import numpy as np

from .bundle import OperatorBundle, _json, export_bundle
from .ir import Kernel
from .jit import CompiledFunction, JITFunction, _NUMPY_TYPES
from .program_bundle import ProgramBundle, _dtype, export_program
from .runtime import file_hash
from .schedule import Schedule
from .types import DType


def _static(value):
    if type(value) in (tuple, list):
        return [type(value).__name__, [_static(v) for v in value]]
    if isinstance(value, DType): return ['DType', value.value]
    if type(value) is float: return ['float', value.hex()]
    if type(value) in (bool, int, str, type(None)): return [type(value).__name__, value]
    raise TypeError('exported defaults must be static scalars/tuples/lists, not tensor contents')


def _schema(value, tensors=None, depth=0):
    if depth > 64 or type(value) is not list or not value or type(value[0]) is not str:
        raise ValueError('invalid function argument schema')
    tag = value[0]
    if tag in ('tensor', 'buffer'):
        if (tensors is None or len(value) != 3 or type(value[1]) is not str or value[1] not in _NUMPY_TYPES
                or type(value[2]) is not list or any(type(d) is not int or d < 0 for d in value[2])):
            raise ValueError('invalid tensor argument schema')
        item = (tag, value[1], tuple(value[2]))
        tensors['_aks_arg_'+str(len(tensors))] = item
        return item
    if len(value) != 2: raise ValueError('invalid static argument schema')
    content = value[1]
    if tag in ('tuple', 'list'):
        if type(content) is not list: raise ValueError('invalid argument container')
        return tag, tuple(_schema(v, tensors, depth+1) for v in content)
    expected = {'bool': bool, 'int': int, 'str': str, 'NoneType': type(None), 'float': str, 'DType': str}
    if tag not in expected or type(content) is not expected[tag]: raise ValueError('invalid static argument type')
    if tag == 'float':
        if float.fromhex(content).hex() != content: raise ValueError('noncanonical static float')
    if tag == 'DType': DType(content)
    return tag, content


def _value(schema):
    tag, value = schema
    if tag in ('tuple', 'list'):
        children = [_value(child) for child in value]
        return tuple(children) if tag == 'tuple' else children
    if tag == 'float': return float.fromhex(value)
    if tag == 'DType': return DType(value)
    return value


def _returns(value, depth=0):
    if value is None: return None, 1
    if type(value) is list and value == ['none', []]: return ('none', ()), 1
    if (depth > 64 or type(value) is not list or len(value) != 2 or
            value[0] not in ('tuple', 'list') or type(value[1]) is not list):
        raise ValueError('invalid return structure')
    children = [_returns(v, depth+1) for v in value[1]]
    return (value[0], tuple(v for v, _ in children)), sum(n for _, n in children)


def export_function(compiled, destination, *, prepared=None, _host_grid=False):
    if os.getpid() != compiled.function._pid:
        raise RuntimeError('source functions cannot be exported after fork')
    parameters = []
    from .logical_tiles import Tile
    specialized = dict(getattr(compiled, 'core', compiled).argument_schema)
    for parameter in compiled.function.definition.signature.parameters.values():
        entry = dict(name=parameter.name, kind=parameter.kind.name)
        from .source_memory import is_buffer_annotation
        if is_buffer_annotation(parameter.annotation, getattr(compiled.function.definition, 'function', None)):
            entry['reference'] = True
        if parameter.default is not inspect.Parameter.empty:
            # Deployment freezes the selected logical geometry; no host tuning
            # or Python source is needed to recover omitted tile arguments.
            entry['default'] = (_static(_value(specialized[parameter.name]))
                                if isinstance(parameter.default, Tile) else _static(parameter.default))
        parameters.append(entry)
    from .source_grid import CompiledGrid, GridArtifact
    grid = isinstance(compiled, (CompiledGrid, GridArtifact))
    shared_grid = grid and getattr(compiled, '_shared', None) is not None
    core = compiled.core if grid else compiled
    composed_grid = grid and core.schedule is None
    from .source_artifact import CompositionArtifact
    composition = not grid and type(core.executable) is CompositionArtifact
    from .plan_choice import ChoiceExecutable
    from .choice_artifact import ChoiceArtifact
    choice = not grid and type(core.executable) in (ChoiceExecutable, ChoiceArtifact)
    kind = 'choice' if choice else ('composition' if composition else
        ('grid' if grid else ('program' if compiled.schedule is None else 'operator')))
    if kind == 'program' and (prepared is None or not prepared.program_bindings):
        raise ValueError('composed programs require a prepared call before export')
    data = dict(format='aks-source-function', version=1, name=compiled.function.__name__,
                parameters=parameters, arguments=core.argument_schema, returns=core.output_schema,
                kernel=compiled.kernel.to_dict(), kind=kind)
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.aks-function-', dir=destination.parent) as temporary:
        root = Path(temporary)/'function'
        if kind == 'program':
            export_program(prepared.native_call.graph, root, bindings=dict(prepared.program_bindings))
        elif choice:
            from .plan_choice_bundle import export_choice
            export_choice(core.executable, root)
            data.update(version=6, dlpack=None)
        elif composed_grid or composition:
            from .grid_composition_bundle import export_composition
            export_composition(core.executable, root)
        else:
            export_bundle(core.executable, root)
        if grid:
            from .grid_bundle import export_grid
            data['version'] = 7 if shared_grid else 4 if composed_grid else 3
            if _host_grid:
                data['grid'] = dict(shape=list(compiled.grid), pool=None, host_workers=compiled._workers)
            else:
                data['grid'] = export_grid(compiled, root)
            data['dlpack'] = None
            if shared_grid:
                from .grid_shared_bundle import export_shared_grid
                data['shared_grid'] = export_shared_grid(compiled, root)
        if composition:
            from .source_artifact import export_runtime
            data.update(version=5, runtime=export_runtime(core.executable, root))
        manifest = ('choice.json' if choice else 'composition.json' if composed_grid or composition
                    else 'program.json' if kind == 'program' else 'manifest.json')
        data['artifact'] = dict(file=manifest, sha256=file_hash(root/manifest))
        runtime = getattr(compiled.function, '_dlpack_runtime', None)
        if runtime is not None:
            if composition or type(compiled) is GridArtifact:
                raise ValueError('unloaded source compositions/grids do not include a DLPack adapter')
            runtime.export(root/'dlpack')
            from .dlpack import _inspect
            adapter = _inspect(root/'dlpack')
            if not grid and not choice: data['version'] = 2
            data['dlpack'] = {name: file_hash(root/name) for name in
                              ('dlpack/artifact.json', 'dlpack/'+adapter['library'])}
        (root/'function.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        FunctionBundle(root, _host_grid=_host_grid)
        if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
        os.rename(root, destination)
    return destination


class FunctionBundle:
    """Inspect a source function without importing its source or loading code."""
    _path = OperatorBundle._path
    manifest = OperatorBundle.manifest

    def __init__(self, directory, *, _host_grid=False):
        self._host_grid = _host_grid
        self.directory = Path(directory).absolute()
        if self.directory.is_symlink(): raise ValueError('function root cannot be a symlink')
        self._manifest = _json(self._path('function.json'))
        self._validate()

    def _validate(self):
        data = self._manifest
        fields = {'format', 'version', 'name', 'parameters', 'arguments', 'returns', 'kernel', 'kind', 'artifact'}
        if type(data) is dict and data.get('version') in (2, 6): fields.add('dlpack')
        if type(data) is dict and data.get('version') in (3, 4, 7): fields.update(('dlpack', 'grid'))
        if type(data) is dict and data.get('version') == 7: fields.add('shared_grid')
        if type(data) is dict and data.get('version') == 5: fields.add('runtime')
        if (type(data) is not dict or set(data) != fields or data['format'] != 'aks-source-function'
                or type(data['version']) is not int or data['version'] not in (1, 2, 3, 4, 5, 6, 7)
                or type(data['name']) is not str or not data['name'].isidentifier()
                or data['kind'] not in ('operator', 'program', 'grid', 'composition', 'choice')
                or (data['version'] in (3, 4, 7)) != (data['kind'] == 'grid')
                or (data['version'] == 5) != (data['kind'] == 'composition')
                or (data['version'] == 6) != (data['kind'] == 'choice')):
            raise ValueError('invalid source function manifest')
        if data['version'] == 2 or data.get('dlpack') is not None:
            from .dlpack import _inspect
            adapter = _inspect(self.directory/'dlpack')
            files = data['dlpack']
            if (type(files) is not dict or set(files) != {'dlpack/artifact.json', 'dlpack/'+adapter['library']}
                    or any(file_hash(self._path(name)) != digest for name, digest in files.items())):
                raise ValueError('function DLPack artifact hash mismatch')
        if type(data['parameters']) is not list or type(data['arguments']) is not list:
            raise ValueError('invalid function parameter list')
        parameters = []
        for record in data['parameters']:
            if (type(record) is not dict or not {'name', 'kind'} <= set(record) or
                    not set(record) <= {'name', 'kind', 'default', 'reference'} or
                    'reference' in record and record['reference'] is not True):
                raise ValueError('invalid function parameter')
            if record['kind'] not in ('POSITIONAL_ONLY', 'POSITIONAL_OR_KEYWORD', 'KEYWORD_ONLY'):
                raise ValueError('unsupported function parameter kind')
            if record['name'] in ('outputs', 'workspace'): raise ValueError('reserved parameter name')
            default = _value(_schema(record['default'])) if 'default' in record else inspect.Parameter.empty
            from .source_memory import Buffer
            annotation = Buffer if record.get('reference') else inspect.Parameter.empty
            parameters.append(inspect.Parameter(record['name'], getattr(inspect.Parameter, record['kind']),
                                                default=default, annotation=annotation))
        self.signature = inspect.Signature(parameters)
        tensors, arguments = {}, []
        for item in data['arguments']:
            if type(item) is not list or len(item) != 2 or type(item[0]) is not str:
                raise ValueError('invalid specialized argument')
            arguments.append((item[0], _schema(item[1], tensors)))
        if [name for name, _ in arguments] != list(self.signature.parameters):
            raise ValueError('specialized arguments differ from function signature')
        self.argument_schema = tuple(arguments)
        def reference_schema(schema, reference):
            if schema[0] in ('tuple', 'list'):
                return all(reference_schema(child, reference) for child in schema[1])
            return schema[0] == 'buffer' if reference else schema[0] != 'buffer'
        for name, schema in arguments:
            reference = self.signature.parameters[name].annotation is Buffer
            if not reference_schema(schema, reference):
                raise ValueError('function reference annotation differs from argument schema')
        self.output_schema, count = _returns(data['returns'])
        self.kernel = Kernel.from_json(json.dumps(data['kernel']))
        from .jit import _NUMPY_TYPES
        if count != len(self.kernel.outputs): raise ValueError('return structure differs from kernel outputs')
        for node in self.kernel.inputs:
            if data['kind'] == 'grid' and node.attr('name').startswith('_aks_grid_id_'):
                continue
            schema = tensors.get(node.attr('name'))
            if (schema is None or _NUMPY_TYPES.get(schema[1]) != node.dtype.value or schema[2] != node.shape or
                    (schema[0] == 'buffer') != (node.op == 'buffer_input')):
                raise ValueError('function input schema differs from kernel')
        artifact = data['artifact']
        composed_grid = data['version'] == 4
        composition = data['version'] == 5
        choice = data['version'] == 6
        manifest = ('choice.json' if choice else 'composition.json' if composed_grid or composition
                    else 'program.json' if data['kind'] == 'program' else 'manifest.json')
        if (type(artifact) is not dict or set(artifact) != {'file','sha256'} or artifact['file'] != manifest
                or file_hash(self._path(manifest)) != artifact['sha256']):
            raise ValueError('function artifact hash mismatch')
        if choice:
            from .plan_choice_bundle import ChoiceBundle
            self.native = ChoiceBundle(self.directory)
        elif composed_grid or composition:
            from .grid_composition_bundle import GridCompositionBundle
            self.native = GridCompositionBundle(self.directory)
        else:
            self.native = ProgramBundle(self.directory) if data['kind'] == 'program' else OperatorBundle(self.directory)
        if data['kind'] in ('operator', 'grid', 'composition', 'choice'):
            if self.native.kernel.digest != self.kernel.digest: raise ValueError('function kernel differs from native artifact')
            if data['kind'] == 'grid':
                from .grid_bundle import inspect_grid
                self.grid = inspect_grid(self)
                if data['version'] == 7:
                    from .grid_shared_bundle import validate_shared_grid
                    self._shared_plan, self._shared_specs = validate_shared_grid(self)
            if composition:
                from .source_artifact import validate_runtime
                validate_runtime(self)
        else:
            native = self.native.manifest
            names = {n.attr('name'): n for n in self.kernel.inputs}
            names.update(('_aks_output_'+str(i), node) for i, node in enumerate(self.kernel.outputs))
            if set(names) != set(native['bindings']): raise ValueError('function program bindings differ')
            for name, node in names.items():
                view = native['views'][native['bindings'][name]]
                if tuple(view['shape']) != node.shape or _NUMPY_TYPES.get(view['dtype']) != node.dtype.value:
                    raise ValueError('function program buffer type differs')
            inputs = {native['views'][native['bindings'][n.attr('name')]]['storage'] for n in self.kernel.inputs}
            outputs = [native['views'][native['bindings']['_aks_output_'+str(i)]] for i in range(count)]
            if any(v['storage'] in inputs for v in outputs):
                raise ValueError('source program outputs must not alias inputs')
            for i, view in enumerate(outputs):
                if any(view['storage'] == v['storage'] and view != v for v in outputs[:i]):
                    raise ValueError('source program output aliases must be identical views')

    def load(self, *, pool=None, cpus=None, max_internal_bytes=1 << 30):
        if self._host_grid:
            raise ValueError('host grid staging artifacts require native export')
        self._validate()
        return LoadedFunction(self, pool=pool, cpus=cpus, max_internal_bytes=max_internal_bytes)


class _SignatureBinding:
    # Reuse metadata-only JIT binding without constructing or tracing a function.
    _bind = JITFunction._bind
    _adopt_dlpack_runtime = JITFunction._adopt_dlpack_runtime

    def __init__(self, bundle, owner=None):
        self._pid = os.getpid()
        self._bundle, self._dlpack_runtime, self._lock = bundle, None, threading.RLock()
        self.__name__ = bundle.manifest['name']
        self.definition = SimpleNamespace(signature=bundle.signature)
        self._owner = owner

    @contextmanager
    def _borrow(self, *, allow_closed=False):
        with self._owner._borrow(allow_closed=allow_closed): yield

    def _get_pool(self, workers):
        if self._owner._pool is None: raise ValueError('loaded grid has no pool')
        return self._owner._pool

    @property
    def pool(self):
        return self._owner._pool

    def _get_dlpack_runtime(self):
        if os.getpid() != self._pid: raise RuntimeError('loaded DLPack functions cannot be used after fork')
        with self._lock:
            if self._dlpack_runtime is None:
                if self._bundle.manifest.get('dlpack') is None:
                    raise ValueError('bundle has no DLPack adapter; export after a DLPack call or pass an owned DLPackTensor')
                from .dlpack import DLPackRuntime
                self._bundle._validate()
                self._dlpack_runtime = DLPackRuntime.load(self._bundle.directory/'dlpack')
            return self._dlpack_runtime


class _ProgramCall:
    def __init__(self, native, outputs):
        self.native, self.outputs = native, tuple(outputs)

    @property
    def graph(self):
        self.native._check_process()
        if self.native._closed: raise RuntimeError('prepared program is closed')
        return self.native._graph

    def __call__(self):
        self.native()
        return self.outputs

    def close(self): self.native.close()


class _ProgramExecutable:
    def __init__(self, bundle, pool, budget):
        self.bundle, self.pool, self.budget = bundle.native, pool, budget
        self.kernel = bundle.kernel
        indices = {node: i for i, node in enumerate(self.kernel.nodes)}
        self.plan = SimpleNamespace(kernel=self.kernel, output_ids=tuple(indices[n] for n in self.kernel.outputs))
        self.data = self.bundle.manifest
        self.views = [self.data['views'][self.data['bindings']['_aks_output_'+str(i)]] for i in range(len(self.kernel.outputs))]
        self.workspace_bytes = sum(s['bytes'] for s in self.data['storages'] if s['anchor'] is None)
        if self.workspace_bytes > budget: raise ValueError('program exceeds internal memory budget')

    def allocate_outputs(self, framework='numpy'):
        slots = {v['storage'] for v in self.views}
        size = sum(self.data['storages'][i]['bytes'] for i in slots)
        if size + self.workspace_bytes > self.budget: raise ValueError('program outputs exceed memory budget')
        arrays, storage = {}, {}
        for view in self.views:
            slot = view['storage']
            if slot in arrays: continue
            storage[slot] = np.empty(self.data['storages'][slot]['bytes'], 'u1')
            array = np.ndarray(tuple(view['shape']), dtype=_dtype(view['dtype']), buffer=storage[slot],
                               offset=view['offset'], strides=tuple(view['strides']))
            if framework == 'torch':
                import torch
                if any(s < 0 for s in array.strides):
                    raise ValueError('PyTorch cannot represent exported negative-stride outputs')
                array = (torch.from_numpy(array.view('u2')).view(torch.bfloat16) if view['dtype'] == 'bfloat16'
                         else torch.from_numpy(array))
            arrays[slot] = array
        return tuple(arrays[v['storage']] for v in self.views)

    def prepare(self, *, outputs=None, workspace=None, **inputs):
        if workspace is not None: raise ValueError('loaded programs own private storage; workspace must be omitted')
        outputs = self.allocate_outputs() if outputs is None else tuple(outputs)
        if len(outputs) != len(self.views): raise ValueError('program output count differs')
        bindings = dict(inputs)
        bindings.update(('_aks_output_'+str(i), array) for i, array in enumerate(outputs))
        native = self.bundle.prepare(bindings, pool=self.pool, max_internal_bytes=self.budget)
        return _ProgramCall(native, outputs)


class _LoadedCall:
    def __init__(self, owner, prepared):
        self.owner, self.prepared, self._closed = owner, prepared, False

    @property
    def outputs(self):
        with self.owner._borrow():
            if self._closed: raise RuntimeError('prepared function is closed')
            return self.prepared.outputs

    def __call__(self):
        with self.owner._borrow():
            if self._closed: raise RuntimeError('prepared function is closed')
            return self.prepared()

    def close(self):
        with self.owner._borrow(allow_closed=True):
            if not self._closed:
                self.prepared.close()
                self._closed = True

    def __enter__(self):
        with self.owner._borrow():
            if self._closed: raise RuntimeError('prepared function is closed')
        return self

    def __exit__(self, *_): self.close()


class LoadedFunction:
    """A fixed specialization with the original source calling convention."""
    def __init__(self, bundle, *, pool=None, cpus=None, max_internal_bytes=1 << 30):
        from .pool import NativePool
        if type(max_internal_bytes) is not int or max_internal_bytes < 0: raise ValueError('invalid memory budget')
        if pool is not None and cpus is not None: raise ValueError('cpus applies only to an owned pool')
        self._pid, self._closed, self._lock = os.getpid(), False, threading.RLock()
        self._owned, self._pool = False, pool
        self.bundle = bundle
        self.__name__, self.__signature__ = bundle.manifest['name'], bundle.signature
        program = bundle.manifest['kind'] == 'program'
        composition = bundle.manifest['kind'] == 'composition'
        choice = bundle.manifest['kind'] == 'choice'
        grid = bundle.manifest['kind'] == 'grid'
        shared_grid = grid and bundle.manifest['version'] == 7
        composed_grid = grid and bundle.manifest['version'] == 4
        grid_pool = bundle.manifest['grid']['pool'] if grid else None
        parallel = program or composition or (bool(bundle.native.workers) if choice else
                                               bundle.native.manifest['kind'] == 'parallel')
        if not parallel and grid_pool is None and (pool is not None or cpus is not None):
            raise ValueError('serial function or empty grid does not use a pool')
        try:
            if choice and bundle.native.workspace_bytes > max_internal_bytes:
                raise ValueError('function exceeds memory budget')
            if composition and bundle.native.plan.workspace_bytes > max_internal_bytes:
                raise ValueError('function exceeds memory budget')
            if grid:
                from .source_grid import CompiledGrid
                from .grid_budget import check_load_budget, pool_storage
                # Bound descriptor/coordinate and workspace costs before opening a pool.
                estimate = SimpleNamespace(kernel=bundle.kernel, workspace_bytes=bundle.native.manifest['workspace_bytes'],
                    stage_count=bundle.native.stage_count if composed_grid else 1)
                preview = CompiledGrid(None, estimate, bundle.grid, max_internal_bytes)
                if shared_grid:
                    from dataclasses import replace
                    from .grid_shared_launch import CompiledSharedPacking
                    from .target import Target
                    preview = replace(preview, _shared=CompiledSharedPacking(bundle._shared_plan, (),
                        Target(**bundle.manifest['shared_grid']['target'])))
                if grid_pool is None:
                    preview._check_budget(outputs=())
                else:
                    if pool is not None and (not isinstance(pool, NativePool) or len(pool.cpus) < grid_pool['workers']):
                        raise ValueError('grid requires a sufficient native pool')
                    if pool is not None and len(pool.cpus) > grid_pool['workers']:
                        pool = pool._worker_view(grid_pool['workers'])
                        self._pool = pool
                    check_load_budget(preview, pool, bundle._path('grid/pool.so'), grid_pool['workers'])
                if grid_pool is not None:
                    if pool is None:
                        pool = NativePool._from_library(bundle._path('grid/pool.so'), grid_pool['workers'], cpus=cpus)
                        self._owned, self._pool = True, pool
                    if not isinstance(pool, NativePool) or len(pool.cpus) != grid_pool['workers']:
                        raise ValueError('grid requires a matching native pool')
                    preview._check_budget(outputs=(), storage=pool_storage(pool))
                    with pool._borrow(): pass
            if parallel and pool is None:
                if composition:
                    runtime = bundle.manifest['runtime']
                    pool = NativePool._from_library(bundle._path(runtime['file']), runtime['workers'], cpus=cpus)
                else:
                    pool = (NativePool._from_library(bundle.native._path('runtime/pool.so'), bundle.native.manifest['workers'], cpus=cpus)
                            if program else bundle.native.create_pool(cpus=cpus))
                self._owned, self._pool = True, pool
            if composition:
                from .source_artifact import load_composition
                workers = bundle.manifest['runtime']['workers']
                if not isinstance(pool, NativePool) or len(pool.cpus) < workers:
                    raise ValueError('composition requires a sufficient native pool')
                if len(pool.cpus) > workers:
                    pool = pool._worker_view(workers)
                executable = load_composition(bundle, pool)
                schedule = None
            elif program:
                if not isinstance(pool, NativePool) or len(pool.cpus) < bundle.native.manifest['workers']:
                    raise ValueError('program requires a sufficient native pool')
                if len(pool.cpus) > bundle.native.manifest['workers']:
                    pool = pool._worker_view(bundle.native.manifest['workers'])
                executable = _ProgramExecutable(bundle, pool, max_internal_bytes)
                schedule = None
            else:
                executable = bundle.native.load(pool=None if grid else pool,
                    **({'max_workspace_bytes': max_internal_bytes} if choice else {}))
                schedule = (None if composed_grid else (bundle.native.schedule if parallel or choice else
                            Schedule(**executable.metadata['metadata']['schedule'])))
                if not grid and executable.workspace_bytes > max_internal_bytes:
                    raise ValueError('function exceeds memory budget')
            operators = (bundle.native.branches if choice else bundle.native._operators
                         if program or composed_grid or composition else (bundle.native,))
            backends = {entry['artifact']['metadata']['backend'] for operator in operators
                        for entry in operator.manifest['libraries'].values()}
            binding = _SignatureBinding(bundle, self)
            self._compiled = CompiledFunction(binding, executable, bundle.argument_schema,
                                               bundle.output_schema, schedule,
                                               next(iter(backends)) if len(backends) == 1 else 'mixed')
            if grid:
                self._compiled = CompiledGrid(binding, self._compiled, bundle.grid, max_internal_bytes)
                if shared_grid:
                    from dataclasses import replace
                    from .grid_shared_bundle import load_shared_grid
                    self._compiled = replace(self._compiled, _shared=load_shared_grid(bundle, pool))
        except BaseException:
            if self._owned: self._pool.close()
            self._closed = True
            raise

    @contextmanager
    def _borrow(self, allow_closed=False):
        if os.getpid() != self._pid: raise RuntimeError('loaded functions cannot be used after fork')
        with self._lock:
            if self._closed and not allow_closed: raise RuntimeError('loaded function is closed')
            yield

    @property
    def kernel(self): return self.bundle.kernel

    @property
    def input_names(self): return self._compiled.input_names

    def register_torch(self, name, **options):
        """Register a loaded specialization without reconstructing its compiler."""
        with self._borrow():
            return self._compiled.register_torch(name, **options)

    def prepare(self, *args, outputs=None, workspace=None, **kwargs):
        with self._borrow():
            return _LoadedCall(self, self._compiled.prepare(*args, outputs=outputs, workspace=workspace, **kwargs))

    def __call__(self, *args, **kwargs):
        with self.prepare(*args, **kwargs) as call: return call()

    def close(self):
        with self._borrow(allow_closed=True):
            if not self._closed:
                if self._owned: self._pool.close()
                self._closed = True

    def __enter__(self):
        with self._borrow(): return self

    def __exit__(self, *_): self.close()

    def __del__(self):
        if getattr(self, '_owned', False) and os.getpid() == self._pid:
            try: self.close()
            except Exception: pass


def load_function(directory, *, pool=None, cpus=None, max_internal_bytes=1 << 30):
    """Load a trusted exported function without its source or a compiler."""
    return FunctionBundle(directory).load(pool=pool, cpus=cpus, max_internal_bytes=max_internal_bytes)
