"""Persistent Linux native workers executing independent prepared ABI-v2 tasks."""

from contextlib import contextmanager, ExitStack
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import threading
import weakref

import numpy as np

from .runtime import Compiler, PreparedCall, cache_lock, file_hash
from .target import Target
from .topology import CpuTopology
from .pool_diagnostics import execution_error


class _Task(ctypes.Structure):
    _fields_ = [('function', ctypes.c_void_p), ('inputs', ctypes.POINTER(ctypes.c_void_p)),
                ('outputs', ctypes.POINTER(ctypes.c_void_p)), ('strides', ctypes.POINTER(ctypes.c_int64)),
                ('workspace', ctypes.c_void_p)]


class _Config(ctypes.Structure):
    _fields_ = [('abi', ctypes.c_uint32), ('workers', ctypes.c_uint32),
                ('cpus', ctypes.POINTER(ctypes.c_int32)), ('sve_bytes', ctypes.c_uint32),
                ('sme_bytes', ctypes.c_uint32)]


class _Stage(ctypes.Structure):
    _fields_ = [('tasks', ctypes.POINTER(_Task)), ('count', ctypes.c_uint64),
                ('policy', ctypes.c_uint32)]


class _Result(ctypes.Structure):
    _fields_ = [('completed', ctypes.c_uint64), ('failed_task', ctypes.c_uint64),
                ('task_status', ctypes.c_int32)]


class _GraphNode(ctypes.Structure):
    _fields_ = [('tasks', ctypes.POINTER(_Task)), ('count', ctypes.c_uint64),
                ('dependencies', ctypes.POINTER(ctypes.c_uint64)),
                ('dependency_count', ctypes.c_uint64)]


class _NativeGraph:
    def __init__(self, pool, nodes):
        self._handle, self._pid = pool._handle, os.getpid()
        self._pointer = ctypes.c_void_p()
        status = self._handle.aks_graph_create(nodes, len(nodes), ctypes.byref(self._pointer))
        if status: raise PoolError(status)

    def __del__(self):
        if getattr(self, '_pointer', None) and os.getpid() == self._pid:
            self._handle.aks_graph_destroy(self._pointer)


class _Info(ctypes.Structure):
    _fields_ = [('tid', ctypes.c_int64), ('cpu', ctypes.c_int32),
                ('sve_bytes', ctypes.c_uint32), ('sme_bytes', ctypes.c_uint32)]


class PoolError(RuntimeError):
    def __init__(self, status, result=None, *, assertion_message=None):
        self.status = status
        self.completed = result.completed if result else 0
        self.failed_task = result.failed_task if result and result.failed_task != (1 << 64) - 1 else None
        self.task_status = result.task_status if result else 0
        self.assertion_message = assertion_message
        names = {1: 'invalid configuration', 2: 'worker initialization failed', 3: 'task failed',
                 4: 'cancelled', 5: 'internal failure', 6: 'nested pool submission', 7: 'pool inherited across fork',
                 8: 'caller affinity or vector-state setup/restoration failed'}
        super().__init__(f"native pool: {names.get(status, status)}; completed={self.completed}, "
                         f"failed_task={self.failed_task}, task_status={self.task_status}" +
                         (f"; kernel assertion failed: {assertion_message}" if assertion_message is not None else ''))


def policy_code(policy):
    if policy not in ('static', 'dynamic', 'caller'):
        raise ValueError('policy must be static, dynamic or caller')
    return ('static', 'dynamic', 'caller').index(policy)


def validate_cpus(workers, cpus, allowed, *, placement='first', numa_nodes=None):
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    allowed = set(allowed)
    if placement not in ('first', 'compact', 'spread', 'single-numa'):
        raise ValueError('placement must be first, compact, spread or single-numa')
    if cpus is not None and (placement != 'first' or numa_nodes is not None):
        raise ValueError('explicit cpus cannot be combined with a placement policy or NUMA filter')
    if placement == 'first' and numa_nodes is not None:
        raise ValueError('NUMA filtering requires an explicit topology placement policy')
    if placement != 'first':
        cpus = CpuTopology.discover(allowed).select(workers, policy=placement, numa_nodes=numa_nodes)
    selected = tuple(sorted(allowed)[:workers]) if cpus is None else tuple(cpus)
    if (len(selected) != workers or any(type(cpu) is not int or cpu not in allowed for cpu in selected)
            or len(set(selected)) != workers):
        raise ValueError('workers require distinct CPUs within the current affinity mask')
    return selected


def _disjoint_batch(accesses):
    """Prove independence from enclosing address ranges, allowing shared reads."""
    spans = []
    for reads, writes in accesses:
        for writing, arrays in ((False, reads), (True, writes)):
            for array in arrays:
                if type(array) is not np.ndarray:
                    return False
                if not array.size:
                    continue
                low = array.ctypes.data
                high = low + array.itemsize
                if array.flags.c_contiguous or array.flags.f_contiguous:
                    high = low + array.nbytes
                else:
                    for extent, stride in zip(array.shape, array.strides):
                        delta = (extent - 1) * stride
                        low += min(0, delta)
                        high += max(0, delta)
                spans.append((low, high, writing))
    end = write_end = 0
    for low, high, writing in sorted(spans):
        if low < (end if writing else write_end):
            return False
        if writing:
            write_end = high
        end = max(end, high)
    return True


def validate_batch(calls, *, shared=()):
    shared = tuple(shared)
    if shared:
        from .shared_memory import validate_shared_batch
        return validate_shared_batch(calls, shared)
    if any(not isinstance(call, PreparedCall) for call in calls):
        raise TypeError('pool tasks must be created by Executable.prepare')
    if len({id(call) for call in calls}) != len(calls):
        raise ValueError('a prepared call cannot occur twice in one batch')
    accesses = [(call.reads, (*call.writes, call.workspace)) for call in calls]
    _validate_parallel_accesses(accesses)


def _validate_parallel_accesses(accesses):
    if len(accesses) > 1 and _disjoint_batch(accesses):
        return
    for index, (reads, writes) in enumerate(accesses):
        for reads_before, writes_before in accesses[:index]:
            if any(np.shares_memory(a, b) for a in writes for b in (*reads_before, *writes_before)):
                raise ValueError('parallel tasks have overlapping writes, inputs or workspaces')
            if any(np.shares_memory(a, b) for a in reads for b in writes_before):
                raise ValueError('parallel tasks have a read-after-write dependency')


def validate_sequence(calls):
    if any(not isinstance(call, PreparedCall) for call in calls):
        raise TypeError('sequence tasks must be created by Executable.prepare')
    tensors = {id(a): a for call in calls for a in (*call.inputs, *call.outputs)}
    scratch = {id(call.workspace): call.workspace for call in calls}
    # Scratch contents are unspecified; only tensor outputs establish dependencies.
    if any(np.shares_memory(workspace, array) for workspace in scratch.values() for array in tensors.values()):
        raise ValueError('sequence workspace must not overlap any tensor input or output')


def build_pool_library(compiler):
    source = Path(__file__).parent / 'native/omp_execution.cpp'
    header = source.with_name('pool.h')
    flags = ['-x', 'c++', '-std=c++17', '-O3', '-shared', '-fPIC', '-pthread', '-fopenmp']
    gcc = os.environ.get('AKS_GCC_ROOT')
    link = ['-lstdc++'] + ([f'-Wl,-rpath,{Path(gcc) / "lib64"}'] if gcc else [])
    metadata = {'abi': 1, 'toolchain': compiler.identity, 'source_sha256': file_hash(source),
                'header_sha256': file_hash(header), 'graph_header_sha256': file_hash(source.with_name('graph.h')),
                'grid_slots_header_sha256': file_hash(source.with_name('grid_slots.h')),
                'graph_sequence_header_sha256': file_hash(source.with_name('graph_sequence.h')),
                'loop_header_sha256': file_hash(source.with_name('loop.h')),
                'loop_program_sha256': file_hash(source.with_name('loop_program.h')),
                'grid_contract_sha256': file_hash(source.with_name('grid_contract.h')),
                'grid_program_sha256': file_hash(source.with_name('grid_program.h')),
                'flags': flags, 'link': link}
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    directory = compiler.cache / ('openmp-' + key)
    with cache_lock(directory):
        library, manifest = directory / 'execution.so', directory / 'artifact.json'
        saved = None
        if library.is_file() and manifest.is_file():
            try:
                saved = json.loads(manifest.read_text())
                if saved['metadata'] != metadata or saved['library_sha256'] != file_hash(library): saved = None
            except (KeyError, ValueError): saved = None
        if saved is None:
            directory.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='build-', dir=directory) as temporary:
                product = Path(temporary) / 'execution.so'
                command = [compiler.identity['compiler'], *compiler.toolchain.flags, *flags,
                           str(source), *link, '-o', str(product)]
                result = subprocess.run(command, capture_output=True, text=True, timeout=120)
                (directory / 'build.log').write_text(result.stdout + result.stderr)
                if result.returncode: raise RuntimeError(f'pool compilation failed: {result.stderr}')
                saved = {'metadata': metadata, 'command': command, 'library_sha256': file_hash(product)}
                os.replace(product, library)
                staged = Path(temporary) / 'artifact.json'
                staged.write_text(json.dumps(saved, indent=2))
                os.replace(staged, manifest)
    return library


class NativePool:
    """Explicit worker budget; synchronous batches, cancelable from another caller.

    Use as a context manager. Calls from multiple host threads are serialized by
    the native pool. Independent pools and external OpenMP/PyTorch threads need
    an application-level shared CPU budget. No memory placement is implied.
    """

    def __init__(self, workers=1, *, cpus=None, compiler=None, placement='first', numa_nodes=None):
        if platform.system() != 'Linux': raise NotImplementedError('native pool currently requires Linux')
        self.cpus = validate_cpus(workers, cpus, os.sched_getaffinity(0),
                                  placement=placement, numa_nodes=numa_nodes)
        self.target = Target.host()
        self.compiler = compiler or Compiler()
        self.library = build_pool_library(self.compiler)
        self._initialize(workers)

    @classmethod
    def _from_library(cls, library, workers, *, cpus=None, placement='first', numa_nodes=None, native_support=None):
        """Construct from a verified bundle library without discovering a compiler."""
        if platform.system() != 'Linux': raise NotImplementedError('native pool currently requires Linux')
        if native_support is not None:
            from .native_support import NativeSupport
            if not isinstance(native_support, NativeSupport):
                raise TypeError('native_support must be an exported NativeSupport')
            native_support._load_module()
            library = native_support.execution_library
        instance = cls.__new__(cls)
        instance.cpus = validate_cpus(workers, cpus, os.sched_getaffinity(0),
                                     placement=placement, numa_nodes=numa_nodes)
        instance.target, instance.compiler = Target.host(), None
        instance._native_support = native_support
        instance.library = Path(library)
        instance._initialize(workers)
        return instance

    @property
    def binding_context(self):
        """Binding provider, distinct from the optional numerical compiler."""
        support = getattr(self, '_native_support', None)
        return support if support is not None else self.compiler

    def _initialize(self, workers, parent=None, *, independent=False):
        try:
            import ml_dtypes
        except ModuleNotFoundError as missing:
            if missing.name != 'ml_dtypes':
                raise
        self._handle = ctypes.CDLL(str(self.library))
        execution_abi = getattr(self._handle, 'aks_openmp_execution_abi', None)
        if execution_abi is None or execution_abi() != 1:
            raise ValueError('legacy execution library: load the operator with current native support')
        declarations = {
            'aks_pool_create': [ctypes.POINTER(_Config), ctypes.POINTER(ctypes.c_void_p)],
            'aks_pool_run': [ctypes.c_void_p, ctypes.POINTER(_Task), ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(_Result)],
            'aks_pool_run_stages': [ctypes.c_void_p, ctypes.POINTER(_Stage), ctypes.c_uint64, ctypes.POINTER(_Result)],
            'aks_pool_cancel': [ctypes.c_void_p],
            'aks_pool_worker': [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_Info)],
            'aks_pool_destroy': [ctypes.c_void_p],
        }
        if hasattr(self._handle, 'aks_pool_view_create'):
            declarations['aks_pool_view_create'] = [ctypes.c_void_p, ctypes.c_uint32,
                                                     ctypes.POINTER(ctypes.c_void_p)]
        if hasattr(self._handle, 'aks_pool_lease_create'):
            declarations['aks_pool_lease_create'] = [ctypes.c_void_p, ctypes.c_uint32,
                                                    ctypes.POINTER(ctypes.c_void_p)]
        # Older AOT pools remain usable for their original staged interface.
        if hasattr(self._handle, 'aks_graph_create'):
            declarations.update({
                'aks_graph_create': [ctypes.POINTER(_GraphNode), ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)],
                'aks_pool_run_graph': [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_Result)],
                'aks_graph_destroy': [ctypes.c_void_p],
            })
        if hasattr(self._handle, 'aks_grid_create'):
            from .grid_launch import _GridStage
            declarations['aks_grid_create'] = [ctypes.POINTER(_GridStage), ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
            if hasattr(self._handle, 'aks_grid_create_slots'):
                declarations['aks_grid_create_slots'] = [ctypes.POINTER(_GridStage), ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_void_p)]
        if hasattr(self._handle, 'aks_graph_sequence_create'):
            from .grid_launch import _GridBinding
            declarations.update({
                'aks_graph_sequence_create': [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64,
                                               ctypes.POINTER(ctypes.c_void_p)],
                'aks_graph_sequence_destroy': [ctypes.c_void_p],
                'aks_pool_run_graph_sequence': [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_Result)],
                'aks_pool_run_graph_sequence_bound': [ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.POINTER(_GridBinding), ctypes.c_uint64, ctypes.POINTER(_Result)],
            })
        if hasattr(self._handle, 'aks_loop_create'):
            from .loop import _LoopNode
            declarations.update({
                'aks_loop_create': [ctypes.POINTER(_LoopNode), ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)],
                'aks_pool_run_loop': [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_Result)],
                'aks_loop_destroy': [ctypes.c_void_p],
                **({'aks_loop_region_task': [ctypes.c_void_p, ctypes.POINTER(_Task)]}
                   if hasattr(self._handle, 'aks_loop_region_task') else {}),
            })
        for name, args in declarations.items():
            function = getattr(self._handle, name)
            function.argtypes, function.restype = args, ctypes.c_int
        self._pid = os.getpid()
        self._parent = parent
        self._condition = threading.Condition()
        self._borrowed, self._closing = 0, False
        self._pointer = ctypes.c_void_p()
        if parent is not None:
            if not hasattr(self._handle, 'aks_pool_view_create'):
                raise NotImplementedError('this native runtime does not support worker-budget views')
            create = self._handle.aks_pool_lease_create if independent else self._handle.aks_pool_view_create
            status = create(parent._pointer, workers, ctypes.byref(self._pointer))
        else:
            cpus_native = (ctypes.c_int32 * workers)(*self.cpus)
            config = _Config(1, workers, cpus_native, (self.target.sve_bits or 0) // 8, (self.target.sme_bits or 0) // 8)
            status = self._handle.aks_pool_create(ctypes.byref(config), ctypes.byref(self._pointer))
        if status: raise PoolError(status)

    def _worker_view(self, workers):
        """Internal compilation budget; reuse root threads and their ownership gate."""
        if type(workers) is not int or not 1 <= workers <= len(self.cpus):
            raise ValueError('worker budget must be a positive integer within the pool CPU budget')
        with self._borrow():
            if workers == len(self.cpus): return self
            owner = getattr(self, '_parent', None) or self
            with owner._condition:
                if not hasattr(owner, '_worker_views'):
                    owner._worker_views = weakref.WeakValueDictionary()
                view = owner._worker_views.get(workers)
                if view is not None and not view._closing and view._pointer:
                    return view
            # Native view creation can wait for a submitted callback; that
            # callback may need the Python ownership lock to finish.
            view = NativePool.__new__(NativePool)
            view.cpus, view.target = owner.cpus[:workers], owner.target
            view.compiler, view.library = owner.compiler, owner.library
            view._native_support = getattr(owner, '_native_support', None)
            view._initialize(workers, parent=owner)
            with owner._condition:
                owner._worker_views[workers] = view
            return view

    def _check_process(self):
        if os.getpid() != self._pid: raise PoolError(7)

    def _acquire_borrow(self):
        self._check_process()
        parent = getattr(self, '_parent', None)
        if parent is not None: parent._acquire_borrow()
        try:
            with self._condition:
                if self._closing or not self._pointer: raise RuntimeError('pool is closed')
                self._borrowed += 1
        except BaseException:
            if parent is not None: parent._release_borrow()
            raise

    def _release_borrow(self):
        with self._condition:
            self._borrowed -= 1
            if self._closing and not self._borrowed:
                self._condition.notify_all()
        parent = getattr(self, '_parent', None)
        if parent is not None: parent._release_borrow()

    @contextmanager
    def _borrow(self):
        self._acquire_borrow()
        try: yield
        finally: self._release_borrow()

    @property
    def workers(self):
        with self._borrow():
            records = []
            for index in range(len(self.cpus)):
                info = _Info()
                status = self._handle.aks_pool_worker(self._pointer, index, ctypes.byref(info))
                if status: raise PoolError(status)
                records.append({key: getattr(info, key) for key, _ in _Info._fields_})
            return tuple(records)

    def run(self, calls, *, policy='dynamic', shared=()):
        policy_value = policy_code(policy)
        calls = tuple(calls)
        validate_batch(calls, shared=shared)
        with self._borrow(), ExitStack() as claims:
            for call in calls:
                claims.enter_context(call._claim())
                call._validate(self.target)
            tasks = (_Task * len(calls))(*(_Task(ctypes.cast(call.executable._call, ctypes.c_void_p),
                call._inputs, call._outputs, call._strides, call.workspace.ctypes.data) for call in calls))
            result = _Result()
            status = self._handle.aks_pool_run(self._pointer, tasks, len(tasks), policy_value, ctypes.byref(result))
            if status: raise execution_error(status, result, calls)
            return tuple(call.outputs for call in calls)

    def prepare(self, calls, *, buffer_checks='python', dispatch='ctypes', shared=()):
        """Freeze tasks, optionally sharing explicitly declared atomic roots."""
        return PreparedBatch(self, calls, buffer_checks=buffer_checks, dispatch=dispatch, shared=shared)

    def prepare_sequence(self, calls, *, buffer_checks='python', dispatch='ctypes'):
        """Freeze an ordered dependent sequence for one checked caller dispatch."""
        return PreparedSequence(self, calls, buffer_checks=buffer_checks, dispatch=dispatch)

    def prepare_stages(self, stages, *, policies=None, buffer_checks='python', dispatch='ctypes'):
        """Freeze dependent stages, with independent tasks inside parallel stages."""
        return PreparedStages(self, stages, policies=policies, buffer_checks=buffer_checks, dispatch=dispatch)

    def prepare_graph(self, calls, *, dependencies=(), policy='auto', buffer_checks='python', dispatch='ctypes'):
        """Infer dependencies; ready policy releases branches without wave barriers."""
        graph_type = PreparedReadyGraph if policy == 'ready' else PreparedGraph
        return graph_type(self, calls, dependencies=dependencies, policy=policy,
                             buffer_checks=buffer_checks, dispatch=dispatch)

    def cancel(self):
        with self._borrow():
            status = self._handle.aks_pool_cancel(self._pointer)
            if status < 0: raise PoolError(-status)
            return bool(status)

    def prepare_loop(self, body, *, buffer_checks='python', dispatch='ctypes'):
        """Prepare nested affine loops with bounded task-template storage."""
        from .loop import PreparedLoop
        return PreparedLoop(self, body, buffer_checks=buffer_checks, dispatch=dispatch)

    def trace(self, *, capacity=4096):
        """Capture bounded native task intervals, including other submitters."""
        from .pool_trace import PoolTrace
        parent = getattr(self, '_parent', None)
        if parent is not None:
            with self._borrow(): return parent.trace(capacity=capacity)
        return PoolTrace(self, capacity=capacity)

    def prepare_regions(self, loops, *, buffer_checks='python', dispatch='ctypes'):
        from .loop import PreparedRegions
        return PreparedRegions(self, loops, buffer_checks=buffer_checks, dispatch=dispatch)

    def close(self):
        self._check_process()
        with self._condition:
            if getattr(self, '_trace_capture', None) is not None:
                raise RuntimeError('finish the pool trace before closing the pool')
            self._closing = True
            while self._borrowed: self._condition.wait()
            if self._pointer:
                status = self._handle.aks_pool_destroy(self._pointer)
                if status: raise PoolError(status)
                self._pointer = ctypes.c_void_p()

    def __enter__(self):
        with self._borrow(): return self

    def __exit__(self, *_): self.close()

    def __del__(self):
        if getattr(self, '_pointer', None) and os.getpid() == self._pid:
            try: self.close()
            except Exception: pass


class PreparedBatch:
    """Reusable task descriptors; alias proof is valid only while metadata matches.

    Buffer contents can change between calls. Shapes, strides, dtypes, pointers
    and flags cannot. The batch retains calls, libraries, buffers and its pool;
    explicit pool closure still invalidates future execution.
    """

    def __init__(self, pool, calls, *, buffer_checks='python', dispatch='ctypes', shared=()):
        if not isinstance(pool, NativePool): raise TypeError('batch requires a NativePool')
        if buffer_checks not in ('python', 'native'): raise ValueError('buffer_checks must be python or native')
        if dispatch not in ('ctypes', 'native'): raise ValueError('dispatch must be ctypes or native')
        calls = tuple(calls)
        shared = tuple(shared)
        if shared and type(self) is not PreparedBatch:
            raise TypeError('shared roots belong to an explicit parallel batch, not an ordered graph')
        with pool._borrow(), ExitStack() as claims:
            if shared:
                validate_batch(calls, shared=shared)
            else:
                self._validate_calls(calls)
            unique_calls = tuple({id(call): call for call in calls}.values())
            for call in unique_calls:
                claims.enter_context(call._claim())
                call._validate(pool.target)
            self._pool, self._calls = pool, calls
            self._shared = shared
            self._unique_calls = unique_calls
            self._outputs = tuple(call.outputs for call in calls)
            self._tasks = (_Task * len(calls))(*(_Task(ctypes.cast(call.executable._call, ctypes.c_void_p),
                call._inputs, call._outputs, call._strides, call.workspace.ctypes.data) for call in calls))
            # Shared inputs and loaded artifacts need only one check per reuse.
            buffers, executables = {}, {}
            for call in calls:
                executables[id(call.executable)] = call.executable
                for array, signature in zip(call._buffers, call._signatures):
                    buffers[id(array)] = (array, signature)
            for array in shared:
                buffers[id(array)] = (array, PreparedCall._signature(array))
            self._buffers = tuple(pair[0] for pair in buffers.values())
            self._signatures = tuple(pair[1] for pair in buffers.values())
            self._executables = tuple(executables.values())
            self._buffer_checks, self._metadata_guard = buffer_checks, None
            if buffer_checks == 'native':
                from .buffer_guard import prepare_native_guard
                self._metadata_guard = prepare_native_guard(pool.binding_context, self._buffers)
            self._lock = threading.Lock()
            self._claim_locks = (self._lock, *(call._lock for call in unique_calls))
            self._dispatch_kind, self._native_dispatch, self._native_replay = dispatch, None, None
            if dispatch == 'native': self._prepare_dispatch(self._tasks)

    def _prepare_dispatch(self, descriptors, *, staged=False):
        from .buffer_guard import prepare_native_dispatch
        with self._pool._borrow():
            self._native_dispatch = prepare_native_dispatch(self._pool.binding_context, self._pool,
                descriptors, (self._tasks, *self._calls), staged=staged)

    @staticmethod
    def _validate_calls(calls):
        validate_batch(calls)
    _policy_code = staticmethod(policy_code)

    @property
    def pool(self): return self._pool

    @property
    def calls(self): return self._calls

    @property
    def shared(self): return getattr(self, '_shared', ())

    @property
    def outputs(self): return self._outputs

    @property
    def buffer_checks(self): return self._buffer_checks

    @property
    def dispatch(self): return self._dispatch_kind

    _claim = PreparedCall._claim

    @contextmanager
    def _claim_all(self):
        # One scope replaces per-call context objects without dropping any locks.
        acquired = 0
        try:
            for lock in self._claim_locks:
                if not lock.acquire(blocking=False):
                    raise RuntimeError('prepared call is already in use')
                acquired += 1
            yield
        finally:
            for index in range(acquired - 1, -1, -1):
                self._claim_locks[index].release()

    def __call__(self, *, policy='dynamic'):
        policy_value = self._policy_code(policy)
        if self._native_replay is not None:
            failure = self._native_replay(self, policy_value)
            if failure is not None: raise execution_error(failure[0], _Result(*failure[1:]), self)
            return self._outputs
        pool = self._pool
        # Retain the same lifetime/lock scopes without generator context objects.
        pool._acquire_borrow()
        acquired = 0
        try:
            for lock in self._claim_locks:
                if not lock.acquire(False):
                    raise RuntimeError('prepared call is already in use')
                acquired += 1
            for executable in self._executables: executable._check_target(pool.target)
            self._validate_metadata()
            if self._native_dispatch is None:
                result = _Result()
                status = self._dispatch(policy_value, result)
                if status: raise execution_error(status, result, self)
            else:
                failure = self._native_dispatch[policy_value]()
                if failure is not None: raise execution_error(failure[0], _Result(*failure[1:]), self)
            return self._outputs
        finally:
            try:
                for index in range(acquired - 1, -1, -1):
                    self._claim_locks[index].release()
            finally: pool._release_borrow()

    def _validate_metadata(self):
        if self._metadata_guard is not None:
            self._metadata_guard()
        elif tuple(PreparedCall._signature(a) for a in self._buffers) != self._signatures:
            raise ValueError('prepared-batch buffer metadata changed; prepare new calls and batch')

    def _retain_buffer_metadata(self, arrays):
        """Retain allocation parents during preparation of derived task views."""
        buffers = tuple({id(a): a for a in (*self._buffers, *arrays)}.values())
        if any(type(a) is not np.ndarray for a in buffers):
            raise TypeError('retained buffers require plain numpy.ndarray')
        with self.pool._borrow(), self._claim_all():
            self._validate_metadata()
            snapshots = {id(a): signature for a, signature in zip(self._buffers, self._signatures)}
            guard = None
            if self._buffer_checks == 'native':
                from .buffer_guard import prepare_native_guard
                guard = prepare_native_guard(self.pool.binding_context, buffers)
            self._buffers = buffers
            self._signatures = tuple(snapshots[id(a)] if id(a) in snapshots else PreparedCall._signature(a)
                                     for a in buffers)
            self._metadata_guard = guard

    def _dispatch(self, policy, result):
        return self.pool._handle.aks_pool_run(self.pool._pointer, self._tasks, len(self._tasks),
                                              policy, ctypes.byref(result))


class PreparedSequence(PreparedBatch):
    """Ordered calls with tensor dependencies, replayed under one caller scope.

    Repeated calls and shared scratch are legal. Returned arrays are live final
    buffers, not snapshots of intermediate values overwritten by later calls.
    """

    _validate_calls = staticmethod(validate_sequence)

    def __init__(self, pool, calls, *, buffer_checks='python', dispatch='ctypes'):
        from .plan_choice import graph_calls
        calls = graph_calls(pool, calls)
        if all(isinstance(call, PreparedCall) for call in calls):
            super().__init__(pool, calls, buffer_checks=buffer_checks, dispatch=dispatch)
            return
        self._initialize_managed(pool, calls, buffer_checks=buffer_checks, dispatch=dispatch)

    def _initialize_managed(self, pool, calls, *, buffer_checks, dispatch, stages=None, policies=None):
        from .parallel import PreparedLaunch
        if not isinstance(pool, NativePool): raise TypeError('sequence requires a NativePool')
        if any(not isinstance(call, PreparedCall) and type(call) is not PreparedLaunch for call in calls):
            raise TypeError('sequence requires PreparedCall or compiler-managed PreparedLaunch')
        if buffer_checks not in ('python', 'native'): raise ValueError('buffer_checks must be python or native')
        if dispatch not in ('ctypes', 'native'): raise ValueError('dispatch must be ctypes or native')
        if any(type(call) is PreparedLaunch and call._batch.pool is not pool for call in calls):
            raise ValueError('managed sequence launches must use the same pool')
        guards = tuple(call._guard if type(call) is PreparedLaunch else call for call in calls)
        with pool._borrow(), ExitStack() as claims:
            validate_sequence(guards)
            if stages is not None:
                for stage, policy in zip(stages, policies):
                    if policy != 'caller':
                        validate_batch(tuple(call._guard if type(call) is PreparedLaunch else call for call in stage))
            unique_guards = tuple({id(guard): guard for guard in guards}.values())
            for guard in unique_guards:
                claims.enter_context(guard._claim())
                guard._validate(pool.target)
            self._pool, self._calls, self._unique_calls = pool, calls, unique_guards
            self._outputs = tuple(call.outputs for call in calls)
            descriptors, groups = [], []
            participants = set()
            if (stages is not None and getattr(self, '_graph_policy', None) == 'auto'
                    and hasattr(pool._handle, 'aks_pool_has_static_participant')):
                from .caller_participant import prepared_participants
                participants = prepared_participants(stages, policies, len(pool.cpus))
            # Copy descriptors, not buffers: stage boundaries protect dependent
            # tensors and allow scratch reuse between complete managed launches.
            def branch_groups(call):
                if isinstance(call, PreparedCall):
                    return (([_Task(ctypes.cast(call.executable._call, ctypes.c_void_p),
                        call._inputs, call._outputs, call._strides, call.workspace.ctypes.data)], 2),)
                elif hasattr(call._batch, '_native_stages'):
                    return tuple(([stage.tasks[i] for i in range(stage.count)], stage.policy)
                                 for stage in call._batch._native_stages)
                else:
                    return ((list(call._batch._tasks), 4 if id(call) in participants else call._policy_value),)

            def append_group(tasks, policy):
                groups.append((len(tasks), policy))
                descriptors.extend(tasks)

            if stages is None:
                for call in calls:
                    for tasks, policy in branch_groups(call): append_group(tasks, policy)
            else:
                for stage, policy in zip(stages, policies):
                    branches = tuple(branch_groups(call) for call in stage)
                    if not branches:
                        append_group([], policy_code(policy))
                    elif policy == 'caller':
                        for branch in branches:
                            for tasks, code in branch: append_group(tasks, code)
                    else:
                        # Independent branches advance in barrier-separated waves.
                        # No consumer can overtake its own preparation stage.
                        waves = max(map(len, branches))
                        code = policy_code(policy)
                        if getattr(self, '_graph_policy', None) == 'auto' and policy == 'dynamic' and waves == 1:
                            from .caller_companion import prepared_companion
                            if prepared_companion(stage, len(pool.cpus)):
                                code = 3
                        for index in range(waves):
                            tasks = [task for branch in branches if index < len(branch)
                                     for task in branch[index][0]]
                            append_group(tasks, code)
            self._tasks = (_Task * len(descriptors))(*descriptors)
            stages, offset = [], 0
            for count, policy in groups:
                pointer = ctypes.cast(ctypes.byref(self._tasks, offset * ctypes.sizeof(_Task)), ctypes.POINTER(_Task))
                stages.append(_Stage(pointer, count, policy))
                offset += count
            self._native_stages = (_Stage * len(stages))(*stages)
            buffers, executables = {}, {}
            for guard in unique_guards:
                executables[id(guard.executable)] = guard.executable
                for array, signature in zip(guard._buffers, guard._signatures):
                    buffers[id(array)] = (array, signature)
            self._buffers = tuple(pair[0] for pair in buffers.values())
            self._signatures = tuple(pair[1] for pair in buffers.values())
            self._executables = tuple(executables.values())
            self._buffer_checks, self._metadata_guard = buffer_checks, None
            if buffer_checks == 'native':
                from .buffer_guard import prepare_native_guard
                self._metadata_guard = prepare_native_guard(pool.binding_context, self._buffers)
            self._lock = threading.Lock()
            self._claim_locks = (self._lock, *(guard._lock for guard in unique_guards))
            self._dispatch_kind, self._native_dispatch, self._native_replay = dispatch, None, None
            if dispatch == 'native': self._prepare_dispatch(self._native_stages, staged=True)

    def _dispatch(self, policy, result):
        if hasattr(self, '_native_stages'):
            return self.pool._handle.aks_pool_run_stages(self.pool._pointer, self._native_stages,
                                                        len(self._native_stages), ctypes.byref(result))
        return super()._dispatch(policy, result)

    @staticmethod
    def _policy_code(policy):
        if policy != 'caller': raise ValueError('dependent sequences require caller policy')
        return 2

    def __call__(self):
        return super().__call__(policy='caller')


class PreparedStages(PreparedBatch):
    """Ordered stages under one pool submission and one checked Python boundary.

    Policies are fixed at preparation; static/dynamic stages contain independent
    calls, caller stages allow ordered dependencies. Scratch may be reused across
    stages but must never alias any tensor in the plan. Outputs use flattened
    stage/call order and refer to live final buffers, not intermediate snapshots.
    Managed launches are allowed: parallel stages merge their internal tasks in
    dependency-preserving waves using the outer policy. Caller stages order whole
    launches while preserving each launch's internal scheduling policy.
    """

    def __init__(self, pool, stages, *, policies=None, buffer_checks='python', dispatch='ctypes'):
        from .plan_choice import graph_calls
        if dispatch not in ('ctypes', 'native'): raise ValueError('dispatch must be ctypes or native')
        stages = tuple(tuple(stage) for stage in stages)
        normalized = iter(graph_calls(pool, (call for stage in stages for call in stage)))
        self._stages = tuple(tuple(next(normalized) for _ in stage) for stage in stages)
        self._policies = (('dynamic',) * len(self._stages) if policies is None else tuple(policies))
        if len(self._policies) != len(self._stages):
            raise ValueError('one policy is required per stage')
        codes = tuple(policy_code(policy) for policy in self._policies)
        calls = tuple(call for stage in self._stages for call in stage)
        if not all(isinstance(call, PreparedCall) for call in calls):
            PreparedSequence._initialize_managed(self, pool, calls,
                buffer_checks=buffer_checks, dispatch=dispatch,
                stages=self._stages, policies=self._policies)
            return
        super().__init__(pool, [call for stage in self._stages for call in stage], buffer_checks=buffer_checks)
        descriptors, offset = [], 0
        for stage, code in zip(self._stages, codes):
            if getattr(self, '_graph_policy', None) == 'auto' and len(pool.cpus) == 1:
                code = 5  # AKS_POOL_AUTO_SERIAL, with a worker fallback on replay.
            pointer = ctypes.cast(ctypes.byref(self._tasks, offset * ctypes.sizeof(_Task)),
                                  ctypes.POINTER(_Task))
            descriptors.append(_Stage(pointer, len(stage), code))
            offset += len(stage)
        self._native_stages = (_Stage * len(descriptors))(*descriptors)
        self._dispatch_kind = dispatch
        if dispatch == 'native': self._prepare_dispatch(self._native_stages, staged=True)

    def _validate_calls(self, calls):
        validate_sequence(calls)
        for stage, policy in zip(self._stages, self._policies):
            if policy != 'caller': validate_batch(stage)

    @property
    def stages(self): return self._stages

    @property
    def policies(self): return self._policies

    def _dispatch(self, policy, result):
        return self.pool._handle.aks_pool_run_stages(self.pool._pointer, self._native_stages,
                                                    len(self._native_stages), ctypes.byref(result))

    def __call__(self):
        return super().__call__()


class PreparedGraph(PreparedStages):
    """Automatically ordered stages for a bound imperative call sequence.

    Outputs retain original call order; calls/stages expose execution order.
    Auto uses caller execution for singleton stages, preserving managed launch
    policies, and dynamic execution for independent multi-call stages.
    """

    def __init__(self, pool, calls, *, dependencies=(), policy='auto', buffer_checks='python', dispatch='ctypes'):
        from .graph import plan_dependencies
        from .plan_choice import graph_calls
        if policy not in ('auto','static','dynamic','caller'):
            raise ValueError('graph policy must be auto, static, dynamic or caller')
        self._graph_policy = policy
        self._original_calls=graph_calls(pool, calls)
        self._dependency_plan=plan_dependencies(self._original_calls,dependencies=dependencies)
        stages=tuple(tuple(self._original_calls[i] for i in indices) for indices in self._dependency_plan.stages)
        policies=tuple(('caller' if len(stage)==1 else 'dynamic') if policy=='auto' else policy for stage in stages)
        super().__init__(pool,stages,policies=policies,buffer_checks=buffer_checks,dispatch=dispatch)
        self._outputs=tuple(call.outputs for call in self._original_calls)

    @property
    def dependency_plan(self): return self._dependency_plan

    @property
    def original_calls(self): return self._original_calls

    def inspect_preparations(self, *, compiler=None, write_scope='submission'):
        from .graph_preparation import inspect_graph_preparations
        return inspect_graph_preparations(self, compiler=compiler, write_scope=write_scope)


class PreparedReadyGraph(PreparedBatch):
    """Ready task groups over one native pool, with no cross-branch wave barrier."""

    def __init__(self, pool, calls, *, dependencies=(), policy='ready', buffer_checks='python', dispatch='ctypes'):
        from .graph import plan_dependencies
        from .plan_choice import graph_calls
        if policy != 'ready': raise ValueError('ready graph requires ready policy')
        self._original_calls = graph_calls(pool, calls)
        self._dependency_plan = plan_dependencies(self._original_calls, dependencies=dependencies)
        self._initialize_graph(pool, buffer_checks=buffer_checks, dispatch=dispatch)

    def _initialize_graph(self, pool, *, buffer_checks, dispatch):
        """Assemble a checked ordinary or compiler-owned dependency plan."""
        from .parallel import PreparedLaunch
        self._graph_policy = 'ready'
        if not isinstance(pool, NativePool): raise TypeError('graph requires a NativePool')
        if dispatch not in ('ctypes', 'native'): raise ValueError('dispatch must be ctypes or native')
        if not hasattr(pool._handle, 'aks_graph_create'):
            raise NotImplementedError('this AOT pool predates ready graph support; use a current pool')
        PreparedSequence._initialize_managed(self, pool, self._original_calls,
            buffer_checks=buffer_checks, dispatch='ctypes')
        from .preparation_dependencies import (PreparationGroup, preparation_groups,
                                               ready_dependencies, coalesce_ready_groups)
        branches, stage_offset, shared_layouts = [], 0, {}
        for call in self._original_calls:
            count = (len(call._batch._native_stages)
                     if type(call) is PreparedLaunch and hasattr(call._batch, '_native_stages') else 1)
            shared = getattr(call.executable, '_shared', None) if type(call) is PreparedLaunch else None
            if shared is not None:
                key = id(shared[0])
                if key not in shared_layouts:
                    shared_layouts[key] = preparation_groups(shared[0])
                branch = shared_layouts[key]
            else:
                branch, offset = [], 0
                for index in range(count):
                    stage = self._native_stages[stage_offset + index]
                    branch.append(PreparationGroup(offset, stage.count, (index - 1,) if index else ()))
                    offset += stage.count
            branches.append(branch)
            stage_offset += count
        edges = tuple((e.source, e.target) for e in self._dependency_plan.edges)
        branches, parents = ready_dependencies(branches, edges)
        descriptors, task_offset = [], 0
        for branch in branches:
            for group in branch:
                pointer = ctypes.cast(ctypes.byref(self._tasks, (task_offset + group.first) * ctypes.sizeof(_Task)),
                                      ctypes.POINTER(_Task))
                descriptors.append(_Stage(pointer, group.count, 1))
            task_offset += sum(g.count for g in branch)
        runs, parents = coalesce_ready_groups(tuple(stage.count for stage in descriptors), parents)
        descriptors = [_Stage(descriptors[run[0]].tasks, sum(descriptors[i].count for i in run), 1)
                       for run in runs]
        arrays = [(ctypes.c_uint64 * len(values))(*sorted(set(values))) for values in parents]
        nodes = (_GraphNode * len(parents))(*(_GraphNode(stage.tasks, stage.count, values, len(values))
            for stage, values in zip(descriptors, arrays)))
        with pool._borrow(): self._graph = _NativeGraph(pool, nodes)
        self._dispatch_kind = dispatch
        if dispatch == 'native':
            from .buffer_guard import prepare_native_graph_dispatch
            with pool._borrow():
                self._native_dispatch = prepare_native_graph_dispatch(pool.binding_context, pool, self._graph, self._calls)

    @property
    def dependency_plan(self): return self._dependency_plan

    @property
    def original_calls(self): return self._original_calls

    inspect_preparations = PreparedGraph.inspect_preparations

    def _dispatch(self, policy, result):
        return self.pool._handle.aks_pool_run_graph(self.pool._pointer, self._graph._pointer, ctypes.byref(result))

    def __call__(self): return super().__call__()
