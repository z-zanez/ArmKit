"""Relocatable bound programs; never serialize tensor contents or addresses."""
import ctypes
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
from types import SimpleNamespace

import numpy as np

from .bfloat16 import bfloat16_dtype, is_numeric_storage
from .bundle import OperatorBundle, _elf, _json, export_bundle, _compatible_pool_header
from .pool import NativePool, PreparedGraph, PreparedReadyGraph
from .runtime import PreparedCall, file_hash
from .access import access_metadata, validate_access_metadata


def _dtype(name):
    dtype = bfloat16_dtype() if name == 'bfloat16' else np.dtype(name)
    if not is_numeric_storage(dtype) or not dtype.isnative:
        raise ValueError('program buffers require native numeric storage')
    return dtype


def _extent(shape, strides, itemsize):
    if not math.prod(shape): return 0, 0
    steps = [(d - 1) * s for d, s in zip(shape, strides)]
    return sum(min(0, s) for s in steps), sum(max(0, s) for s in steps) + itemsize


def _span(array):
    low, high = _extent(array.shape, array.strides, array.dtype.itemsize)
    return array.ctypes.data + low, array.ctypes.data + high


def _record(array):
    if type(array) is not np.ndarray: raise TypeError('program bindings require plain numpy.ndarray')
    if not array.dtype.isnative or not is_numeric_storage(array.dtype):
        raise ValueError('program buffers require native numeric storage')
    _dtype(array.dtype.name)
    return dict(dtype=array.dtype.name, shape=list(array.shape), strides=list(array.strides),
                writeable=bool(array.flags.writeable))


def _buffer_layout(arrays):
    spans = [_span(array) for array in arrays]
    groups = []
    order = sorted((i for i,a in enumerate(arrays) if a.size), key=lambda i: spans[i])
    order.extend(i for i,a in enumerate(arrays) if not a.size)
    for index in order:
        low, high = spans[index]
        if high > low and groups and groups[-1][1] > low and groups[-1][0] < groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], high)
            groups[-1][2].append(index)
        else:
            groups.append([low, high, [index]])
    views = [None] * len(arrays)
    for slot, (low, high, indices) in enumerate(groups):
        for index in indices:
            views[index] = dict(_record(arrays[index]), storage=slot,
                               offset=arrays[index].ctypes.data - low if arrays[index].size else 0)
    return views, groups


def _view_extent(view):
    low, high = _extent(view['shape'], view['strides'], _dtype(view['dtype']).itemsize)
    return view['offset'] + low, view['offset'] + high


def _defined_reads(data):
    public_slots = {data['views'][i]['storage'] for i in data['bindings'].values()}
    writes = []
    for call_index in data['sequence']:
        call = data['calls'][call_index]
        for index in call['inputs']:
            view = data['views'][index]
            if not math.prod(view['shape']) or view['storage'] in public_slots: continue
            low, high = _view_extent(view)
            covered = any(all(w[k] == view[k] for k in ('storage','offset','shape','strides','dtype')) for w in writes)
            intervals = sorted(_view_extent(w) for w in writes if w['storage'] == view['storage']
                and _dense(w))
            cursor = low
            for begin, end in intervals:
                if begin <= cursor: cursor = max(cursor, end)
            if not covered and cursor < high:
                raise ValueError('read-before-write buffer must have a public storage binding')
        writes.extend(data['views'][i] for i in call['outputs'])


def _dense(view):
    step = _dtype(view['dtype']).itemsize
    for stride, size in sorted((abs(s),d) for d,s in zip(view['shape'],view['strides']) if d > 1):
        if stride != step: return False
        step *= size
    return True


def _validate_plan(data):
    plan, count = data['dependency_plan'], len(data['sequence'])
    if type(plan['count']) is not int or plan['count'] != count: raise ValueError('program dependency count mismatch')
    edges, remaining, successors = [], [0]*count, [[] for _ in range(count)]
    allowed = {'read-after-write','write-after-read','write-after-write','workspace-reuse','repeated-call','explicit'}
    explicit = []
    for edge in plan['edges']:
        source, target, reasons = edge['source'], edge['target'], edge['reasons']
        if (any(type(i) is not int or not 0 <= i < count for i in (source,target)) or source == target
                or not reasons or any(not isinstance(r,str) or r not in allowed for r in reasons)
                or sorted(set(reasons)) != reasons):
            raise ValueError('invalid program dependency edge')
        edges.append((source,target))
        remaining[target] += 1
        successors[source].append(target)
        if 'explicit' in reasons: explicit.append([source,target])
    if edges != sorted(set(edges)) or data['dependencies'] != explicit:
        raise ValueError('program dependencies are noncanonical')
    stages, visited = [], 0
    ready = [i for i,value in enumerate(remaining) if value == 0]
    while ready:
        stages.append(ready)
        visited += len(ready)
        following = []
        for source in ready:
            for target in successors[source]:
                remaining[target] -= 1
                if not remaining[target]: following.append(target)
        ready = sorted(following)
    if visited != count or plan['stages'] != stages: raise ValueError('invalid program dependency stages')


def _validate_schema(data):
    def fields(record, schema):
        if type(record) is not dict or any(type(record.get(k)) is not t for k,t in schema.items()):
            raise ValueError('invalid program manifest structure')

    fields(data, dict(format=str, version=int, policy=str, workers=int, views=list,
        storages=list, bindings=dict, calls=list, sequence=list, dependencies=list,
        dependency_plan=dict, operators=list, platform=dict, files=dict))
    for storage in data['storages']:
        fields(storage, dict(bytes=int))
        if 'anchor' not in storage or (storage['anchor'] is not None and type(storage['anchor']) is not str):
            raise ValueError('invalid program storage anchor')
    for view in data['views']:
        fields(view, dict(dtype=str, shape=list, strides=list, offset=int, storage=int, writeable=bool))
    for call in data['calls']:
        fields(call, dict(operator=int, inputs=list, outputs=list, workspace=int))
    plan = data['dependency_plan']
    fields(plan, dict(count=int, edges=list, stages=list))
    for edge in plan['edges']:
        fields(edge, dict(source=int, target=int, reasons=list))
    for indices in (*plan['stages'], *data['dependencies']):
        if type(indices) is not list or any(type(i) is not int for i in indices):
            raise ValueError('invalid program dependency indices')
    if any(len(pair) != 2 for pair in data['dependencies']):
        raise ValueError('invalid program explicit dependencies')
    if any(type(name) is not str for name in data['operators']):
        raise ValueError('invalid program operator path')
    for name, digest in data['files'].items():
        if (type(name) is not str or type(digest) is not str or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError('invalid program file identity')


def _virtual_views(data):
    # NumPy's bounded overlap solver reads metadata only. These virtual views
    # MUST NEVER be read or executed. Different storage slots are disjoint.
    from .graph import _overlap
    arrays = []
    for record in data['views']:
        interface = dict(version=3, shape=tuple(record['shape']), strides=tuple(record['strides']),
            typestr=_dtype(record['dtype']).str, data=((1 << 20)+record['offset'], True))
        proxy = SimpleNamespace(__array_interface__=interface)
        arrays.append(np.asarray(proxy))
    # Reuse the exact bounded overlap solver, but only for views of the same slot.
    slots = {id(array):view['storage'] for array,view in zip(arrays,data['views'])}
    overlap = lambda a,b: slots[id(a)] == slots[id(b)] and _overlap(a,b)
    return arrays, overlap


def _private_parallel_workspace(bundle, call, views):
    """Reconstruct the managed launch's private slots from recorded affine strides."""
    from .runtime import workspace_layout
    from .static_scratch import static_task_groups
    from .tensor_plan import binding_view
    from .workspace_demand import required, validate

    def strides(index):
        view = views[index]
        width = _dtype(view['dtype']).itemsize
        if any(s % width for s in view['strides']):
            raise ValueError('program strides must be whole elements')
        return tuple(s // width for s in view['strides'])

    inputs = [strides(index) for index in call['inputs']]
    outputs = [strides(index) for index in call['outputs']]
    names = tuple(node.attr('name') for node in bundle.kernel.inputs)
    manifest = bundle.manifest
    sizes = []
    for task, key in zip(bundle.plan.tasks, manifest['children']):
        meta = manifest['libraries'][key]['artifact']['metadata']
        size = meta['workspace_bytes']
        demand = meta.get('workspace_demand')
        if demand is not None:
            validate(demand, size)
            bindings = {b.name: b for b in task.bindings}
            bound = []
            for node in task.kernel.inputs:
                view = binding_view(bindings[node.attr('name')], names)
                root = inputs[view['root']]
                bound.extend(sum(coef * stride for coef, stride in zip(row, root))
                             for row in view['strides'])
            if meta['abi'] == 3:
                bound.extend(s for output in outputs for s in output)
            size = required(demand, tuple(bound))
        sizes.append(size)
    workers = bundle.schedule.threads
    if bundle.schedule.task_policy == 'static' and len(sizes) > workers:
        groups = static_task_groups(len(sizes), workers)
        sizes = [max(sizes[i] for i in group) for group in groups]
    return workspace_layout(sizes)[1]


def _layout_plan(data):
    from .graph import _plan_accesses
    arrays, overlap = _virtual_views(data)
    calls = []
    for call in data['calls']:
        inputs, outputs = tuple(arrays[i] for i in call['inputs']), tuple(arrays[i] for i in call['outputs'])
        fields = dict(inputs=inputs, outputs=outputs, workspace=arrays[call['workspace']])
        if 'input_access' in call:
            records = call['input_access']
            if len(records) != len(inputs): raise ValueError('program input access arity mismatch')
            fields['reads'] = tuple(a for a, r in zip(inputs, records) if r['read'])
            fields['writes'] = tuple(a for a, r in zip(inputs, records) if r['write']) + outputs
        calls.append(SimpleNamespace(**fields))
    return _plan_accesses(tuple(calls[i] for i in data['sequence']),dependencies=data['dependencies'],overlap=overlap)


def export_program(program, destination, *, bindings):
    """Export a prepared graph; bindings name live-in tensors and public outputs.

    A named view covering a storage group's entire span anchors that group on
    reload. Other groups are allocated privately, preserving all relative views.
    Read-before-write storage must be public; no hidden constants are copied.
    """
    if type(program) not in (PreparedGraph, PreparedReadyGraph):
        raise TypeError('export_program requires a prepared dependency graph')
    if hasattr(program, '_original_preparation_graph'):
        from .program_preparation_bundle import export_preparation_program
        return export_preparation_program(program, destination, bindings=bindings)
    if not isinstance(bindings, dict) or any(not isinstance(k, str) or not k for k in bindings):
        raise ValueError('bindings require nonempty string names')
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with program.pool._borrow(), program._claim_all():
        program._validate_metadata()
        calls = list(dict.fromkeys(program.original_calls))
        guards = [call._guard if hasattr(call, '_guard') else call for call in calls]
        arrays = list({id(a):a for guard in guards for a in (*guard.inputs, *guard.outputs, guard.workspace)}.values())
        for array in bindings.values():
            _record(array)
            if not any(array is a for a in arrays): arrays.append(array)
        signatures = tuple(PreparedCall._signature(a) for a in arrays)
        indices = {id(a):i for i,a in enumerate(arrays)}
        views, groups = _buffer_layout(arrays)
        public = {name:indices[id(array)] for name,array in bindings.items()}
        storages = []
        for slot, (low, high, members) in enumerate(groups):
            names = [name for name,index in public.items() if views[index]['storage'] == slot]
            anchors = [name for name in names if _span(bindings[name]) == (low, high)]
            if names and not anchors:
                raise ValueError('a public binding must cover the complete shared storage span')
            if names and any(views[i]['writeable'] for i in members):
                anchors = [name for name in anchors if bindings[name].flags.writeable]
                if not anchors:
                    raise ValueError('writable storage requires a writable public anchor')
            storages.append(dict(bytes=high-low, anchor=anchors[0] if anchors else None))
        executables = list(dict.fromkeys(guard.executable for guard in guards))
        data = dict(format='aks-program-bundle', version=1, policy=program._graph_policy,
            workers=len(program.pool.cpus), views=views, storages=storages, bindings=public,
            calls=[dict(operator=executables.index(guard.executable), inputs=[indices[id(a)] for a in guard.inputs],
                        outputs=[indices[id(a)] for a in guard.outputs], workspace=indices[id(guard.workspace)]) for guard in guards],
            sequence=[calls.index(call) for call in program.original_calls],
            dependencies=[[e.source,e.target] for e in program.dependency_plan.edges if 'explicit' in e.reasons],
            dependency_plan=program.dependency_plan.to_dict())
        for record, guard in zip(data['calls'], guards):
            record.update(access_metadata(guard.executable.kernel))
        _defined_reads(data)
        with tempfile.TemporaryDirectory(prefix='.aks-program-', dir=destination.parent) as temporary:
            root = Path(temporary) / 'program'
            root.mkdir()
            data['operators'] = []
            for index, executable in enumerate(executables):
                name = f'operators/{index}'
                export_bundle(executable, root / name)
                data['operators'].append(name)
            native = Path(__file__).parent / 'native'
            (root / 'runtime').mkdir()
            for source, name in ((program.pool.library, 'pool.so'), (native/'pool.h', 'pool.h'), (native/'graph.h', 'graph.h')):
                shutil.copyfile(source, root/'runtime'/name)
                if file_hash(source) != file_hash(root/'runtime'/name): raise ValueError('runtime changed during export')
            data['platform'] = _elf(root/'runtime/pool.so')
            data['files'] = {p.relative_to(root).as_posix():file_hash(p) for p in root.rglob('*') if p.is_file()}
            (root/'program.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
            ProgramBundle(root)
            if tuple(PreparedCall._signature(a) for a in arrays) != signatures:
                raise ValueError('program buffer metadata changed during export')
            program._validate_metadata()
            if destination.exists(): raise FileExistsError(destination)
            os.rename(root, destination)
    return destination


class ProgramBundle:
    """Inspect without loading code; bundles must be trusted and immutable."""
    _path = OperatorBundle._path
    manifest = OperatorBundle.manifest

    def __init__(self, directory):
        self.directory = Path(directory).absolute()
        if self.directory.is_symlink(): raise ValueError('program root cannot be a symlink')
        self._manifest = _json(self._path('program.json'))
        self._validate()

    def _validate(self):
        data = self._manifest
        _validate_schema(data)
        if data.get('format') != 'aks-program-bundle' or type(data.get('version')) is not int or data['version'] not in (1, 2):
            raise ValueError('unsupported program format')
        if (data['version'] == 2) != ('shared_preparation' in data):
            raise ValueError('program preparation version mismatch')
        if data['policy'] not in ('auto','static','dynamic','caller','ready') or type(data['workers']) is not int or data['workers'] < 1:
            raise ValueError('invalid program policy or worker budget')
        for name, digest in data['files'].items():
            if not isinstance(digest, str) or len(digest) != 64 or file_hash(self._path(name)) != digest:
                raise ValueError('program file hash mismatch: '+name)
        for name in ('pool.h','graph.h'):
            key = 'runtime/'+name
            if not (_compatible_pool_header(data['files'].get(key)) if name == 'pool.h' else
                    data['files'].get(key) in (file_hash(Path(__file__).parent/'native'/name),
                                               'ce88d1d0558650428080e19625befc7c3283380933db69eda7b5ba179c5b090c')):
                raise ValueError('program runtime header mismatch')
        if 'runtime/pool.so' not in data['files'] or _elf(self._path('runtime/pool.so')) != data['platform']:
            raise ValueError('invalid program pool library')
        operators = []
        if len(set(data['operators'])) != len(data['operators']): raise ValueError('duplicate operator directory')
        for name in data['operators']:
            manifest = name+'/manifest.json'
            if manifest not in data['files']: raise ValueError('unhashed operator manifest')
            bundle = OperatorBundle(self._path(manifest).parent)
            if bundle.manifest['platform'] != data['platform']: raise ValueError('program platform mismatch')
            if any(data['files'].get(name+'/'+path) != digest for path,digest in bundle.manifest['files'].items()):
                raise ValueError('operator files missing from program identity')
            if bundle.manifest['kind'] == 'parallel' and bundle.schedule.threads != data['workers']:
                raise ValueError('operator worker budget mismatch')
            operators.append(bundle)
        def index(value, values):
            if type(value) is not int or not 0 <= value < len(values): raise ValueError('invalid program index')
            return values[value]
        for storage in data['storages']:
            if type(storage['bytes']) is not int or not 0 <= storage['bytes'] < 1 << 63:
                raise ValueError('invalid program storage size')
        for view in data['views']:
            slot = index(view['storage'], data['storages'])
            if (type(view['offset']) is not int or type(view['writeable']) is not bool
                    or not isinstance(view['shape'], list) or not isinstance(view['strides'], list)
                    or len(view['shape']) != len(view['strides'])
                    or any(type(d) is not int or d < 0 for d in view['shape'])
                    or any(type(s) is not int for s in view['strides'])):
                raise ValueError('invalid program view')
            low, high = _view_extent(view)
            if low < 0 or high > slot['bytes'] or view['offset'] < 0:
                raise ValueError('program view exceeds storage')
        for name,value in data['bindings'].items():
            if not isinstance(name,str) or not name: raise ValueError('invalid binding name')
            index(value, data['views'])
        for slot, storage in enumerate(data['storages']):
            public = [i for i in data['bindings'].values() if data['views'][i]['storage'] == slot]
            anchor = storage['anchor']
            if anchor is None:
                if public: raise ValueError('public storage requires an anchor')
            elif (anchor not in data['bindings'] or data['bindings'][anchor] not in public
                  or _view_extent(data['views'][data['bindings'][anchor]]) != (0,storage['bytes'])):
                raise ValueError('invalid public storage anchor')
            elif (not data['views'][data['bindings'][anchor]]['writeable']
                  and any(v['writeable'] for v in data['views'] if v['storage'] == slot)):
                raise ValueError('writable storage requires a writable public anchor')
        for call in data['calls']:
            bundle = index(call['operator'], operators)
            validate_access_metadata(bundle.kernel, call)
            for refs, nodes in ((call['inputs'],bundle.kernel.inputs),(call['outputs'],bundle.kernel.outputs)):
                if len(refs) != len(nodes): raise ValueError('operator arity mismatch')
                for ref, node in zip(refs,nodes):
                    view = index(ref,data['views'])
                    if tuple(view['shape']) != node.shape or _dtype(view['dtype']) != np.dtype(node.dtype.numpy_name):
                        raise ValueError('operator buffer contract mismatch')
            workspace = index(call['workspace'],data['views'])
            manifest = bundle.manifest
            needed = manifest['workspace_bytes']
            if manifest['kind'] == 'serial':
                metadata = manifest['libraries'][manifest['children'][0]]['artifact']['metadata']
                demand = metadata.get('workspace_demand')
                if demand is not None:
                    from .workspace_demand import required, validate
                    validate(demand, needed)
                    refs = call['inputs'] + (call['outputs'] if metadata['abi'] == 3 else [])
                    strides = []
                    for ref in refs:
                        view = data['views'][ref]
                        width = _dtype(view['dtype']).itemsize
                        if any(s % width for s in view['strides']):
                            raise ValueError('program strides must be whole elements')
                        strides.extend(s // width for s in view['strides'])
                    needed = required(demand, tuple(strides))
            available = math.prod(workspace['shape']) * _dtype(workspace['dtype']).itemsize
            if (available < needed and manifest['kind'] == 'parallel'
                    and not bundle.schedule.shared_packing):
                needed = _private_parallel_workspace(bundle, call, data['views'])
            if available < needed:
                raise ValueError('program workspace too small')
        for value in data['sequence']: index(value,data['calls'])
        if set(data['sequence']) != set(range(len(data['calls']))): raise ValueError('unused program calls')
        _validate_plan(data)
        _defined_reads(data)
        self._operators = operators
        if data['version'] == 2:
            from .program_preparation_bundle import validate_preparation_program
            validate_preparation_program(self)

    def prepare(self, bindings, *, pool=None, cpus=None, max_internal_bytes=1 << 30,
                native_support=None, buffer_checks='python', dispatch='ctypes'):
        """Bind fresh public arrays and allocate private spans; no compiler needed."""
        self._validate()
        if buffer_checks not in ('python', 'native'):
            raise ValueError('buffer_checks must be python or native')
        if dispatch not in ('ctypes', 'native'):
            raise ValueError('dispatch must be ctypes or native')
        if pool is not None and native_support is not None:
            raise ValueError('native_support applies only to an owned pool')
        data = self._manifest
        if not isinstance(bindings,dict) or bindings.keys() != data['bindings'].keys():
            raise ValueError('program binding names differ')
        bindings = dict(bindings)
        if type(max_internal_bytes) is not int or max_internal_bytes < 0: raise ValueError('invalid internal memory budget')
        capacities = (self._preparation_storage[2] if data['version'] == 2
                      else tuple(s['bytes'] for s in data['storages']))
        needed = sum(size for slot, size in enumerate(capacities)
                     if slot == len(data['storages']) or data['storages'][slot]['anchor'] is None)
        if needed > max_internal_bytes: raise ValueError('program exceeds internal memory budget')
        signatures = {}
        for name,array in bindings.items():
            expected = data['views'][data['bindings'][name]]
            if _record(array) != {k:expected[k] for k in ('dtype','shape','strides','writeable')}:
                raise ValueError('public buffer contract differs: '+name)
            signatures[name] = PreparedCall._signature(array)
        storage, ranges = [], []
        for slot,size in enumerate(capacities):
            spec = data['storages'][slot] if slot < len(data['storages']) else dict(anchor=None)
            anchor = spec['anchor']
            if anchor is None:
                value = np.empty(size,np.uint8)
                begin = value.ctypes.data
            else:
                array = bindings[anchor]
                begin, end = _span(array)
                if end-begin != size: raise ValueError('public storage span changed')
                value = (ctypes.c_ubyte * size).from_address(begin)
                value._program_owner = array
            end = begin+size
            if any(max(begin,a) < min(end,b) for a,b in ranges):
                raise ValueError('distinct program storage slots now overlap')
            ranges.append((begin,end))
            storage.append(value)
        for name,array in bindings.items():
            view = data['views'][data['bindings'][name]]
            if array.size and array.ctypes.data != ranges[view['storage']][0]+view['offset']:
                raise ValueError('public buffer alias relationship changed')
        arrays = []
        for view in data['views']:
            array = np.ndarray(tuple(view['shape']), dtype=_dtype(view['dtype']),
                buffer=storage[view['storage']], offset=view['offset'], strides=tuple(view['strides']))
            array.flags.writeable = view['writeable']
            arrays.append(array)
        owned = pool is None
        if not owned and cpus is not None: raise ValueError('cpus applies only to an owned pool')
        if owned: pool = NativePool._from_library(self._path('runtime/pool.so'), data['workers'],
                                                 cpus=cpus, native_support=native_support)
        try:
            if not isinstance(pool,NativePool) or len(pool.cpus) < data['workers']:
                raise ValueError('program requires a sufficient native pool')
            if len(pool.cpus) != data['workers']:
                pool = pool._worker_view(data['workers'])
            executables = [bundle.load(pool=pool) if bundle.manifest['kind']=='parallel' else bundle.load()
                           for bundle in self._operators]
            calls = []
            for record in data['calls']:
                executable = executables[record['operator']]
                inputs = {n.attr('name'):arrays[i] for n,i in zip(executable.kernel.inputs,record['inputs'])}
                method = executable.prepare_launch if hasattr(executable,'prepare_launch') else executable.prepare
                calls.append(method(**inputs, outputs=tuple(arrays[i] for i in record['outputs']),
                                    workspace=arrays[record['workspace']]))
            graph = pool.prepare_graph([calls[i] for i in data['sequence']], policy=data['policy'],
                                       dependencies=data['dependencies'], buffer_checks=buffer_checks, dispatch=dispatch)
            if graph.dependency_plan.to_dict() != data['dependency_plan']:
                raise ValueError('rebound program dependency plan differs')
            if data['version'] == 2:
                from .program_preparation_bundle import bind_preparation_program
                slot, offset, _ = self._preparation_storage
                workspace = np.ndarray((self._preparation_layout.workspace_bytes,), dtype=np.uint8,
                    buffer=storage[slot], offset=offset)
                graph = bind_preparation_program(self, graph, workspace,
                    buffer_checks=buffer_checks, dispatch=dispatch)
            if any(PreparedCall._signature(bindings[n]) != s for n,s in signatures.items()):
                raise ValueError('public metadata changed during preparation')
            return PreparedProgram(graph, bindings, signatures, arrays, storage, owned)
        except BaseException:
            if owned: pool.close()
            raise


class PreparedProgram:
    def __init__(self, graph, bindings, signatures, arrays, storage, owned):
        self._graph, self._pid = graph, os.getpid()
        self._bindings, self._signatures = dict(bindings), signatures
        self._arrays, self._storage, self._owned = arrays, storage, owned
        self._closed, self._lock = False, threading.Lock()

    @property
    def bindings(self): return dict(self._bindings)

    @property
    def outputs(self): return self._graph.outputs

    @property
    def dependency_plan(self): return self._graph.dependency_plan

    def _check_process(self):
        if os.getpid() != self._pid: raise RuntimeError('prepared programs cannot be used after fork')

    def __call__(self):
        self._check_process()
        if not self._lock.acquire(False): raise RuntimeError('prepared program is already in use')
        try:
            if self._closed: raise RuntimeError('prepared program is closed')
            if any(PreparedCall._signature(self._bindings[n]) != s for n,s in self._signatures.items()):
                raise ValueError('program public buffer metadata changed')
            return self._graph()
        finally: self._lock.release()

    def close(self):
        self._check_process()
        with self._lock:
            if not self._closed:
                if self._owned: self._graph.pool.close()
                self._closed = True

    def __enter__(self):
        self._check_process()
        if self._closed: raise RuntimeError('prepared program is closed')
        return self
    def __exit__(self,*_): self.close()

    def __del__(self):
        if getattr(self,'_owned',False) and os.getpid() == self._pid:
            try: self.close()
            except Exception: pass
