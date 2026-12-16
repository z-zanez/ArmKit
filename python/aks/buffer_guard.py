"""Optional compiled metadata checks; kernel numerical code is unchanged."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig
import tempfile
import threading

import numpy as np


_modules = {}
_lock = threading.Lock()


def _after_fork():
    global _lock
    _lock = threading.Lock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)


def _require_runtime(compiler):
    if platform.system() != 'Linux' or platform.python_implementation() != 'CPython':
        raise NotImplementedError('native buffer checks currently require Linux CPython')
    if compiler is None:
        raise ValueError('native buffer checks require a compiler or exported NativeSupport')


def _load_module(compiler):
    _require_runtime(compiler)
    from .native_support import NativeSupport
    if isinstance(compiler, NativeSupport):
        return compiler._load_module()
    from .runtime import cache_lock, file_hash
    source = Path(__file__).parent / 'native/buffer_guard.cpp'
    includes = tuple(dict.fromkeys((sysconfig.get_path('include'), sysconfig.get_path('platinclude'), np.get_include())))
    if not all(path and Path(path).is_dir() for path in includes):
        raise RuntimeError('Python and NumPy development headers are required for native buffer checks')
    suffix = sysconfig.get_config_var('EXT_SUFFIX')
    metadata = {'source': file_hash(source), 'header': file_hash(source.with_name('pool.h')),
        'graph_header': file_hash(source.with_name('graph.h')),
        'toolchain': compiler.identity,
        'python': sys.version, 'soabi': sysconfig.get_config_var('SOABI'), 'numpy': np.__version__,
        'includes': includes, 'suffix': suffix}
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    directory = compiler.cache / ('buffer-guard-' + key)
    with _lock:
        module = _modules.get(str(directory))
        if module is None:
            with cache_lock(directory):
                directory.mkdir(exist_ok=True)
                library = directory / ('_aks_buffer_guard' + suffix)
                manifest = directory / 'artifact.json'
                valid = False
                if library.is_file() and manifest.is_file():
                    try:
                        saved = json.loads(manifest.read_text())
                        valid = saved['key'] == key and saved['library_sha256'] == file_hash(library)
                    except (ValueError, KeyError): pass
                if not valid:
                    with tempfile.TemporaryDirectory(prefix='build-', dir=directory) as temp:
                        product = Path(temp) / library.name
                        command = [compiler.identity['compiler'], *compiler.toolchain.flags,
                            '-std=c++17', '-O3', '-shared', '-fPIC', *(f'-I{path}' for path in includes),
                            str(source), '-lstdc++', '-o', str(product)]
                        gcc = os.environ.get('AKS_GCC_ROOT')
                        if gcc: command.append(f'-Wl,-rpath,{Path(gcc) / "lib64"}')
                        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
                        (directory / 'build.log').write_text(result.stdout + result.stderr)
                        if result.returncode: raise RuntimeError(f'buffer guard compilation failed: {result.stderr}')
                        saved = {'key': key, 'metadata': metadata, 'command': command,
                                 'library_sha256': file_hash(product)}
                        os.replace(product, library)
                        staged = Path(temp) / 'artifact.json'
                        staged.write_text(json.dumps(saved, indent=2))
                        os.replace(staged, manifest)
            spec = importlib.util.spec_from_file_location('_aks_buffer_guard', library)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _modules[str(directory)] = module
    return module


def prepare_native_guard(compiler, arrays):
    _require_runtime(compiler)
    arrays = tuple(arrays)
    if any(type(array) is not np.ndarray for array in arrays):
        raise TypeError('native buffer checks require plain numpy.ndarray buffers')
    return _load_module(compiler).make_guard(arrays)


def prepare_native_target_probe(compiler):
    from .target import Target, _NativeHostProbe, _DEFAULT_HOST_QUERY
    module = _load_module(compiler)
    host = Target.host
    if getattr(host, '__func__', None) is not _DEFAULT_HOST_QUERY:
        return None
    return _NativeHostProbe(module.query_vector_lengths, host())


def prepare_native_serial_dispatch(compiler, call, *, dependencies=()):
    """Internal bridge; PreparedCall owns the lock and live validation scope."""
    import ctypes
    module = _load_module(compiler)
    executable = call.executable
    # Retain descriptors and allocations, not the parent call (no owner cycle).
    owners = (executable, executable._handle, executable._call, call._buffers,
              call._inputs, call._outputs, call._strides, call._workspace_pointer)
    return module.make_serial_dispatch(ctypes.cast(executable._call, ctypes.c_void_p).value,
        ctypes.addressof(call._inputs), ctypes.addressof(call._outputs),
        ctypes.addressof(call._strides), call._workspace_pointer.value, owners,
        *((dependencies,) if dependencies else ()))


def prepare_native_dispatch(compiler, pool, descriptors, retained, *, staged=False):
    """Internal bridge: caller must hold the pool borrow and prepared-call locks."""
    import ctypes
    from .pool import _Task, _Stage
    module = _load_module(compiler)
    layout = (ctypes.sizeof(_Task), *(_Task.__dict__[name].offset for name, _ in _Task._fields_),
              ctypes.sizeof(_Stage), *(_Stage.__dict__[name].offset for name, _ in _Stage._fields_))
    if module.dispatch_layout() != layout:
        raise RuntimeError('native dispatch descriptor ABI mismatch')
    function = pool._handle.aks_pool_run_stages if staged else pool._handle.aks_pool_run
    owners = (pool, pool._handle, pool._pointer, descriptors, tuple(retained))
    return tuple(module.make_dispatch(ctypes.cast(function, ctypes.c_void_p).value,
        pool._pointer.value, ctypes.addressof(descriptors), len(descriptors), policy, staged, owners)
        for policy in range(3))


def prepare_native_replay(compiler):
    """Checked scope executor; the plan is passed per call to avoid owner cycles."""
    return _load_module(compiler).replay_checked


def prepare_native_graph_dispatch(compiler, pool, graph, retained):
    """Bind the opaque prepared DAG; the caller retains its checked scope."""
    import ctypes
    module = _load_module(compiler)
    owners = (pool, pool._handle, pool._pointer, graph, tuple(retained))
    invoke = module.make_dispatch(ctypes.cast(pool._handle.aks_pool_run_graph, ctypes.c_void_p).value,
        pool._pointer.value, graph._pointer.value, 0, 1, 2, owners)
    return (invoke,) * 3


def prepare_native_entry(compiler, executable):
    """Bind immutable operand contracts; actual arrays are inspected per call."""
    import ctypes
    from .runtime import Executable, permits_inplace
    _require_runtime(compiler)
    if type(executable) is not Executable:
        raise TypeError('native ordinary entry requires a serial Executable')
    kernel = executable.kernel
    if not kernel.is_concrete:
        raise ValueError('native entry requires a concrete kernel')
    from .access import input_accesses
    inputs = tuple((node.attr('name'), np.dtype(node.dtype.numpy_name), node.shape) +
                   ((record.reference, record.write) if record.reference else ())
                   for node, record in zip(kernel.inputs, input_accesses(kernel)))
    outputs = tuple((np.dtype(node.dtype.numpy_name), node.shape) for node in kernel.outputs)
    return _load_module(compiler).make_entry(
        ctypes.cast(executable._call, ctypes.c_void_p).value, inputs, outputs,
        executable.workspace_bytes, permits_inplace(kernel),
        (executable._handle, executable._call, kernel), np.shares_memory,
        executable.metadata['metadata'].get('abi', 2) == 3)


def prepare_native_loop_dispatch(compiler, pool, loop, retained):
    """The loop and graph entrypoints share the opaque-plan/result signature."""
    import ctypes
    module = _load_module(compiler)
    owners = (pool, pool._handle, pool._pointer, loop, tuple(retained))
    invoke = module.make_dispatch(ctypes.cast(pool._handle.aks_pool_run_loop, ctypes.c_void_p).value,
        pool._pointer.value, loop._pointer.value, 0, 1, 2, owners)
    return (invoke,) * 3
