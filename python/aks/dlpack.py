"""Explicit CPU DLPack interoperability without a framework dependency.

Native artifacts are executable code. Load only trusted runtime directories;
content hashes detect corruption, not maliciously replaced manifests.
"""

import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from types import SimpleNamespace

import numpy as np

from .runtime import cache_lock, file_hash


def _compatibility():
    root = Path(__file__).parent / 'native'
    return dict(format=1, system=platform.system(), machine=platform.machine(),
                python=sys.version, soabi=sysconfig.get_config_var('SOABI'),
                source=file_hash(root / 'dlpack_entry.cpp'), header=file_hash(root / 'dlpack.h'))


def _inspect(directory, *, compatible=False):
    from .bundle import OperatorBundle, _json
    root = SimpleNamespace(directory=Path(directory).absolute())
    if root.directory.is_symlink(): raise ValueError('DLPack runtime root cannot be a symlink')
    manifest = _json(OperatorBundle._path(root, 'artifact.json'))
    if (type(manifest) is not dict or set(manifest) != {'compatibility', 'library', 'sha256', 'build', 'command'}
            or type(manifest['compatibility']) is not dict or type(manifest['library']) is not str):
        raise ValueError('invalid DLPack runtime manifest')
    name = manifest['library']
    if not name.startswith('_aks_dlpack.') or not name.endswith(('.so', '.pyd')):
        raise ValueError('invalid DLPack runtime library name')
    library = OperatorBundle._path(root, name)
    if type(manifest['sha256']) is not str or file_hash(library) != manifest['sha256']:
        raise ValueError('DLPack runtime library identity mismatch')
    if compatible and manifest['compatibility'] != _compatibility():
        raise ValueError('DLPack runtime compatibility mismatch')
    return manifest


def _load(directory):
    directory = Path(directory)
    manifest = _inspect(directory, compatible=True)
    name = '_aks_dlpack' + sysconfig.get_config_var('EXT_SUFFIX')
    if manifest['library'] != name or file_hash(directory / name) != manifest['sha256']:
        raise ValueError('DLPack runtime library identity mismatch')
    spec = importlib.util.spec_from_file_location('_aks_dlpack', directory / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, manifest


def _request_capsule(producer, protocol):
    if protocol not in ('auto', 'legacy', 'versioned'):
        raise ValueError('protocol must be auto, legacy or versioned')
    if tuple(producer.__dlpack_device__()) != (1, 0):
        raise BufferError('DLPack requires CPU device (1, 0)')
    method = producer.__dlpack__
    keywords = {}
    if protocol == 'versioned':
        keywords['max_version'] = (1, 0)
    elif protocol == 'auto':
        # Negotiate before invoking user code; never retry an exporter TypeError.
        # Uninspectable legacy builtins remain usable without guessed keywords.
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            pass
        else:
            try:
                signature.bind(max_version=(1, 0))
            except TypeError:
                pass
            else:
                keywords['max_version'] = (1, 0)
    return method(**keywords)


class DLPackRuntime:
    """Build the CPU adapter once, or load an exported compiler-free adapter."""

    def __init__(self, *, compiler):
        compatibility = _compatibility()
        if compatibility['system'] != 'Linux' or platform.python_implementation() != 'CPython':
            raise NotImplementedError('DLPack native adapter requires Linux CPython')
        identity = dict(compatibility=compatibility, compiler=compiler.identity)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = compiler.cache / ('dlpack-' + key)
        with cache_lock(directory):
            directory.mkdir(exist_ok=True)
            if not (directory / 'artifact.json').exists():
                name = '_aks_dlpack' + sysconfig.get_config_var('EXT_SUFFIX')
                with tempfile.TemporaryDirectory(dir=directory, prefix='build-') as temp:
                    product = Path(temp) / name
                    source = Path(__file__).parent / 'native/dlpack_entry.cpp'
                    includes = tuple(dict.fromkeys((sysconfig.get_path('include'), sysconfig.get_path('platinclude'))))
                    command = [compiler.identity['compiler'], *compiler.toolchain.flags,
                               '-std=c++17', '-O3', '-shared', '-fPIC',
                               *(f'-I{p}' for p in includes), str(source), '-lstdc++', '-o', str(product)]
                    if os.environ.get('AKS_GCC_ROOT'):
                        command.append(f'-Wl,-rpath,{Path(os.environ["AKS_GCC_ROOT"]) / "lib64"}')
                    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
                    (directory / 'build.log').write_text(result.stdout + result.stderr)
                    if result.returncode:
                        raise RuntimeError('DLPack adapter compilation failed: ' + result.stderr)
                    manifest = dict(compatibility=compatibility, library=name,
                                    sha256=file_hash(product), build=identity, command=command)
                    os.replace(product, directory / name)
                    staged = Path(temp) / 'artifact.json'
                    staged.write_text(json.dumps(manifest, indent=2))
                    os.replace(staged, directory / 'artifact.json')
        self.directory, self._pid = directory, os.getpid()
        self._module, self.manifest = _load(directory)

    @classmethod
    def load(cls, directory):
        result = cls.__new__(cls)
        result.directory, result._pid = Path(directory), os.getpid()
        result._module, result.manifest = _load(directory)
        return result

    def _check_process(self):
        if os.getpid() != self._pid:
            raise RuntimeError('create or load a DLPack runtime in the child process')

    def export(self, directory):
        self._check_process()
        manifest = _inspect(self.directory, compatible=True)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        for name in ('artifact.json', manifest['library']):
            shutil.copyfile(self.directory / name, directory / name)
        _load(directory)
        return directory

    def from_capsule(self, capsule, *, copy=None):
        """Consume an owned capsule exactly once; malformed imports also release it."""
        self._check_process()
        if copy is not None and type(copy) is not bool:
            raise TypeError('copy must be None, True or False')
        storage = self._module.consume(capsule)
        if copy is False and storage.metadata()['copied']:
            raise BufferError('producer copied storage despite copy=False')
        return DLPackTensor(self, storage.copy() if copy else storage)

    def from_dlpack(self, producer, *, copy=None, protocol='auto'):
        self._check_process()
        if copy is not None and type(copy) is not bool:
            raise TypeError('copy must be None, True or False')
        return self.from_capsule(_request_capsule(producer, protocol), copy=copy)

    def from_buffer(self, buffer):
        """Share a native-endian Python buffer, including readonly NumPy arrays."""
        self._check_process()
        if isinstance(buffer, np.ndarray) and buffer.dtype.name == 'bfloat16':
            from .bfloat16 import bfloat16_dtype
            if buffer.dtype != bfloat16_dtype():
                raise TypeError('BF16 storage requires ml_dtypes.bfloat16')
            return DLPackTensor(self, self._module.from_bfloat_buffer(buffer.view(np.uint16)))
        return DLPackTensor(self, self._module.from_buffer(buffer))

    def bind(self, executable):
        from .runtime import Executable
        from .parallel import ParallelExecutable
        self._check_process()
        if type(executable) not in (Executable, ParallelExecutable):
            raise TypeError('DLPack binding requires a concrete serial or parallel executable')
        return _BoundExecutable(self, executable)


class DLPackTensor:
    """A CPU storage lease. Metadata support does not imply kernel dtype support."""

    def __init__(self, runtime, storage):
        self._runtime, self._storage = runtime, storage

    @property
    def metadata(self):
        self._runtime._check_process()
        return self._storage.metadata()

    @property
    def shape(self): return self.metadata['shape']

    @property
    def strides(self): return self.metadata['strides']

    @property
    def dtype(self): return self.metadata['dtype']

    @property
    def readonly(self): return self.metadata['readonly']

    def __dlpack_device__(self):
        self._runtime._check_process()
        return (1, 0)

    def __dlpack__(self, stream=None, *, max_version=None, dl_device=None, copy=None):
        self._runtime._check_process()
        if stream is not None:
            raise BufferError('CPU DLPack does not accept a stream')
        if dl_device is not None and tuple(dl_device) != (1, 0):
            raise BufferError('DLPack export cannot move data to another device')
        if copy is not None and type(copy) is not bool:
            raise TypeError('copy must be None, True or False')
        if max_version is not None and (not isinstance(max_version, tuple) or len(max_version) != 2 or
                any(type(n) is not int or n < 0 for n in max_version)):
            raise TypeError('max_version must be a pair of nonnegative integers')
        versioned = max_version is not None and max_version >= (1, 0)
        storage = self._storage.copy() if copy else self._storage
        return storage.export(versioned, copy is True)

    @property
    def __array_interface__(self):
        data = self.metadata
        code, bits, lanes = data['dtype']
        kinds = {0: 'i', 1: 'u', 2: 'f', 5: 'c', 6: 'b'}
        if code not in kinds:
            raise TypeError('this DLPack dtype has no standard NumPy representation; use DLPack export')
        dtype = np.dtype(kinds[code] + str(bits // 8))
        return dict(version=3, shape=data['shape'], typestr=dtype.str,
                    strides=tuple(s * dtype.itemsize for s in data['strides']),
                    data=(data['pointer'], data['readonly']))

    def numpy(self):
        """Return a zero-copy view retaining this lease; BF16 needs ml_dtypes."""
        if self.dtype == (4, 16, 1):
            from .bfloat16 import bfloat16_dtype
            dtype = bfloat16_dtype()
            return np.asarray(_BFloatView(self)).view(dtype)
        return np.asarray(self)

    def copy(self):
        self._runtime._check_process()
        return DLPackTensor(self._runtime, self._storage.copy())


class _BFloatView:
    def __init__(self, tensor):
        self.tensor = tensor

    @property
    def __array_interface__(self):
        data = self.tensor.metadata
        return dict(version=3, shape=data['shape'], typestr=np.dtype(np.uint16).str,
                    strides=tuple(s * 2 for s in data['strides']),
                    data=(data['pointer'], data['readonly']))


class _BoundExecutable:
    def __init__(self, runtime, executable):
        self.runtime, self.executable = runtime, executable

    def _view(self, value):
        if isinstance(value, np.ndarray):
            return value
        if isinstance(value, DLPackTensor):
            return value.numpy()
        return self.runtime.from_dlpack(value, copy=False).numpy()

    def prepare(self, *, outputs=None, workspace=None, **inputs):
        self.runtime._check_process()
        inputs = {name: self._view(value) for name, value in inputs.items()}
        outputs = None if outputs is None else tuple(self._view(value) for value in outputs)
        workspace = None if workspace is None else self._view(workspace)
        prepared = self.executable.prepare(outputs=outputs, workspace=workspace, **inputs)
        return _PreparedDLPackCall(self.runtime, prepared)

    def __call__(self, *, outputs=None, workspace=None, **inputs):
        return self.prepare(outputs=outputs, workspace=workspace, **inputs)()


class _PreparedDLPackCall:
    def __init__(self, runtime, prepared):
        self.runtime, self.prepared = runtime, prepared
        self.outputs = tuple(runtime.from_buffer(array) for array in prepared.outputs)

    def __call__(self):
        self.runtime._check_process()
        self.prepared()
        return self.outputs
