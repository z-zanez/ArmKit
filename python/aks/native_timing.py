"""Explicit native-only instrumentation; ordinary prepared calls stay checked."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np

from .parallel import PreparedLaunch
from .pool import (PreparedSequence, PreparedStages, PreparedGraph,
                   PreparedReadyGraph, _Result, _Task, _Stage)
from .runtime import PreparedCall, cache_lock, file_hash
from .program_bundle import PreparedProgram
from .loop import PreparedLoop, PreparedRegions


class _TimingResult(ctypes.Structure):
    _fields_ = [('elapsed_ns', ctypes.c_uint64), ('completed', ctypes.c_uint64),
                ('status', ctypes.c_int32), ('pool', _Result)]


def build_timing_library(compiler):
    source = Path(__file__).parent / 'native/timing.cpp'
    header = source.with_name('pool.h')
    graph_header = source.with_name('graph.h')
    flags = ['-x', 'c++', '-std=c++17', '-O3', '-shared', '-fPIC']
    metadata = {'abi': 1, 'toolchain': compiler.identity, 'source_sha256': file_hash(source),
                'header_sha256': file_hash(header), 'graph_header_sha256': file_hash(graph_header),
                'loop_header_sha256': file_hash(source.with_name('loop.h')),
                'flags': flags}
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    directory = compiler.cache / ('timing-' + key)
    with cache_lock(directory):
        library, manifest = directory / 'timing.so', directory / 'artifact.json'
        saved = None
        if library.is_file() and manifest.is_file():
            try:
                saved = json.loads(manifest.read_text())
                if saved['metadata'] != metadata or saved['library_sha256'] != file_hash(library): saved = None
            except (KeyError, ValueError): saved = None
        if saved is None:
            directory.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='build-', dir=directory) as temporary:
                product = Path(temporary) / 'timing.so'
                command = [compiler.identity['compiler'], *compiler.toolchain.flags,
                           *flags, str(source), '-o', str(product)]
                result = subprocess.run(command, capture_output=True, text=True, timeout=120)
                (directory / 'build.log').write_text(result.stdout + result.stderr)
                if result.returncode: raise RuntimeError(f'timing helper compilation failed: {result.stderr}')
                saved = {'metadata': metadata, 'command': command, 'library_sha256': file_hash(product)}
                os.replace(product, library)
                staged = Path(temporary) / 'artifact.json'
                staged.write_text(json.dumps(saved, indent=2))
                os.replace(staged, manifest)
    return library


class NativeTimer:
    """Measure repeated native submissions after validating the retained buffers.

    Requires exclusive access to all buffers for the batch, just like tuning.
    Packing and pool dispatch remain timed; Python guards, binding, compilation,
    allocations and correctness checks are not. This is not an application entry.
    Program repetitions replay the complete graph, including all preparation
    stages. Inputs modified by a program are not restored between repetitions.
    """

    def __init__(self, compiler):
        if platform.system() != 'Linux':
            raise NotImplementedError('native timing requires Linux')
        self.library = build_timing_library(compiler)
        self.evidence = {'path': str(self.library), 'sha256': file_hash(self.library),
                         'clock': 'CLOCK_MONOTONIC_RAW', 'abi': 1}
        self._handle = ctypes.CDLL(str(self.library))
        self._handle.aks_time_serial.argtypes = [ctypes.POINTER(_Task), ctypes.c_uint64,
                                                 ctypes.POINTER(_TimingResult)]
        self._handle.aks_time_pool.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(_Task), ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64,
            ctypes.POINTER(_TimingResult)]
        self._handle.aks_time_serial.restype = self._handle.aks_time_pool.restype = ctypes.c_int
        self._handle.aks_time_stages.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(_Stage), ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(_TimingResult)]
        self._handle.aks_time_stages.restype = ctypes.c_int
        self._handle.aks_time_graph.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(_TimingResult)]
        self._handle.aks_time_graph.restype = ctypes.c_int
        self._handle.aks_time_loop.argtypes = self._handle.aks_time_graph.argtypes
        self._handle.aks_time_loop.restype = ctypes.c_int

    def measure(self, call, repetitions):
        from .composition import PreparedComposition
        from .source_grid import _GridLaunch
        if type(repetitions) is not int or not 1 <= repetitions < (1 << 64):
            raise ValueError('repetitions must be an integer in [1, 2**64)')
        if type(call) is _GridLaunch:
            return self._measure_grid(call, repetitions)
        if type(call) is PreparedComposition:
            return self.measure(call.graph, repetitions)
        if type(call) is PreparedProgram:
            return self._measure_deployed(call, repetitions)
        if type(call) in (PreparedSequence, PreparedStages, PreparedGraph, PreparedReadyGraph, PreparedLoop, PreparedRegions):
            return self._measure_program(call, repetitions)
        if type(call) not in (PreparedCall, PreparedLaunch):
            raise TypeError('native timing requires a prepared kernel, launch, sequence, stages, graph, loop or AOT program')
        guard = call if type(call) is PreparedCall else call._guard
        if any(type(array) is not np.ndarray for array in guard._buffers):
            raise TypeError('native timing requires plain NumPy buffers')
        result = _TimingResult()
        if type(call) is PreparedCall:
            with guard._claim():
                guard._validate()
                task = _Task(ctypes.cast(call.executable._call, ctypes.c_void_p),
                             call._inputs, call._outputs, call._strides, call._workspace_pointer)
                status = self._handle.aks_time_serial(ctypes.byref(task), repetitions, ctypes.byref(result))
                if result.status:
                    from .assertions import raise_status
                    raise_status(call.executable.kernel, result.status)
        else:
            pool = call._batch.pool
            with pool._borrow(), guard._claim():
                guard._validate(pool.target)
                if call._staged_dispatch:
                    stages = call._batch._native_stages
                    status = self._handle.aks_time_stages(ctypes.cast(pool._handle.aks_pool_run_stages, ctypes.c_void_p),
                        pool._pointer, stages, len(stages), repetitions, ctypes.byref(result))
                else:
                    tasks = call._batch._tasks
                    status = self._handle.aks_time_pool(ctypes.cast(pool._handle.aks_pool_run, ctypes.c_void_p),
                        pool._pointer, tasks, len(tasks), call._policy_value, repetitions, ctypes.byref(result))
                if result.status:
                    from .pool_diagnostics import execution_error
                    raise execution_error(result.status, result.pool, call._batch)
        if status or result.completed != repetitions or not result.elapsed_ns:
            raise RuntimeError(f'invalid native timing result: status={status}, completed={result.completed}')
        return result.elapsed_ns / repetitions

    def _measure_grid(self, launch, repetitions):
        from .grid_launch import PreparedCompactGrid
        from .grid_shared_launch import PreparedSharedGrid
        from .source_grid import _GridBatch
        batch = launch.batch
        if type(batch) in (PreparedReadyGraph, PreparedCompactGrid, PreparedSharedGrid):
            return self._measure_program(batch, repetitions)
        if type(batch) is not _GridBatch:
            raise ValueError('native grid timing requires a nonempty prepared grid')
        if any(type(a) is not np.ndarray for a in batch._buffers):
            raise TypeError('native grid timing requires plain NumPy buffers')
        result, pool = _TimingResult(), batch.pool
        with pool._borrow(), batch._claim_all():
            for executable in batch._executables: executable._check_target(pool.target)
            launch._validate()
            status = self._handle.aks_time_pool(
                ctypes.cast(pool._handle.aks_pool_run, ctypes.c_void_p), pool._pointer,
                batch._tasks, len(batch._tasks), batch._policy_code('dynamic'),
                repetitions, ctypes.byref(result))
            if result.status:
                from .pool_diagnostics import execution_error
                raise execution_error(result.status, result.pool, batch)
        if status or result.completed != repetitions or not result.elapsed_ns:
            raise RuntimeError(f'invalid native timing result: status={status}, completed={result.completed}')
        return result.elapsed_ns / repetitions

    def _measure_deployed(self, program, repetitions):
        # Preserve the AOT wrapper's public-buffer guards as well as graph guards.
        program._check_process()
        if not program._lock.acquire(False): raise RuntimeError('prepared program is already in use')
        try:
            if program._closed: raise RuntimeError('prepared program is closed')
            if any(PreparedCall._signature(program._bindings[n]) != s for n, s in program._signatures.items()):
                raise ValueError('program public buffer metadata changed')
            return self.measure(program._graph, repetitions)
        finally: program._lock.release()

    def _measure_program(self, program, repetitions):
        from .grid_launch import PreparedCompactGrid
        from .grid_shared_launch import PreparedSharedGrid
        if any(type(array) is not np.ndarray for array in program._buffers):
            raise TypeError('native timing requires plain NumPy buffers')
        result = _TimingResult()
        pool = program.pool
        with pool._borrow(), program._claim_all():
            for executable in program._executables: executable._check_target(pool.target)
            program._validate_metadata()
            if type(program) is PreparedSharedGrid:
                status = self._handle.aks_time_graph(
                    ctypes.cast(pool._handle.aks_pool_run_graph_sequence, ctypes.c_void_p),
                    pool._pointer, program._sequence._pointer, program.task_count,
                    repetitions, ctypes.byref(result))
            elif type(program) is PreparedLoop:
                status = self._handle.aks_time_loop(
                    ctypes.cast(pool._handle.aks_pool_run_loop, ctypes.c_void_p),
                    pool._pointer, program._loop._pointer, program.task_count, repetitions, ctypes.byref(result))
            elif type(program) is PreparedRegions:
                status = self._handle.aks_time_pool(ctypes.cast(pool._handle.aks_pool_run, ctypes.c_void_p),
                    pool._pointer, program._tasks, len(program._tasks), 0, repetitions, ctypes.byref(result))
            elif type(program) in (PreparedReadyGraph, PreparedCompactGrid):
                count = program.task_count if type(program) is PreparedCompactGrid else len(program._tasks)
                status = self._handle.aks_time_graph(
                    ctypes.cast(pool._handle.aks_pool_run_graph, ctypes.c_void_p),
                    pool._pointer, program._graph._pointer, count, repetitions, ctypes.byref(result))
            elif hasattr(program, '_native_stages'):
                stages = program._native_stages
                status = self._handle.aks_time_stages(
                    ctypes.cast(pool._handle.aks_pool_run_stages, ctypes.c_void_p),
                    pool._pointer, stages, len(stages), repetitions, ctypes.byref(result))
            else:
                # A sequence of ordinary calls uses a single caller-policy batch.
                tasks = program._tasks
                status = self._handle.aks_time_pool(ctypes.cast(pool._handle.aks_pool_run, ctypes.c_void_p),
                    pool._pointer, tasks, len(tasks), 2, repetitions, ctypes.byref(result))
            if result.status:
                from .pool_diagnostics import execution_error
                raise execution_error(result.status, result.pool, program)
        if status or result.completed != repetitions or not result.elapsed_ns:
            raise RuntimeError(f'invalid native timing result: status={status}, completed={result.completed}')
        return result.elapsed_ns / repetitions
