"""Relocatable CPython bindings for trusted AOT operators and pools.

Keep exported directories immutable during use. Hashes detect corruption, not
malicious code; this loader is not a sandbox for untrusted shared libraries.
"""

import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import sys
import sysconfig
import tempfile

import numpy as np

from .bundle import _elf, _json
from .runtime import file_hash


def _compatibility():
    machine = platform.machine().lower()
    return dict(system=platform.system(), machine={'arm64': 'aarch64', 'amd64': 'x86_64'}.get(machine, machine),
                implementation=platform.python_implementation(), python=sys.version,
                soabi=sysconfig.get_config_var('SOABI'), suffix=sysconfig.get_config_var('EXT_SUFFIX'),
                numpy=np.__version__, pointer_bits=struct.calcsize('P') * 8, byteorder=sys.byteorder)


def _sources():
    root = Path(__file__).parent
    return {name: file_hash(root / name) for name in
            ('native/buffer_guard.cpp', 'native/omp_execution.cpp', 'native/pool.h', 'native/graph.h',
             'native/grid_slots.h', 'native/graph_sequence.h',
             'native/loop.h', 'native/loop_program.h', 'native/grid_contract.h', 'native/grid_program.h', 'loop.py',
             'buffer_guard.py', 'pool.py', 'parallel.py', 'runtime.py', 'target.py')}


class NativeSupport:
    """Checked, compiler-free provider for the optional native Python bindings."""

    def __init__(self, directory):
        self._directory = Path(directory).resolve(strict=True)
        manifest = self._path('native-support.json')
        self._manifest_hash = file_hash(manifest)
        self._validate()

    @property
    def directory(self):
        return self._directory

    @property
    def manifest(self):
        return self._validate()

    @property
    def execution_library(self):
        return self._path(self._validate()['pool'])

    def create_pool(self, workers=1, *, cpus=None, placement='first', numa_nodes=None):
        """Load the exported runtime independently of an operator's older pool."""
        from .pool import NativePool
        data = self._validate()
        return NativePool._from_library(self._path(data['pool']), workers, cpus=cpus,
            placement=placement, numa_nodes=numa_nodes, native_support=self)

    def _path(self, name):
        if (type(name) is not str or not name or name in ('.', '..')
                or '/' in name or '\\' in name or ':' in name):
            raise ValueError('invalid native support file path')
        path = self._directory / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != self._directory:
            raise ValueError('native support files must be regular local files')
        return path

    def _validate(self):
        manifest = self._path('native-support.json')
        if file_hash(manifest) != self._manifest_hash:
            raise ValueError('native support manifest changed')
        data = _json(manifest)
        if (type(data) is not dict or data.get('format') != 'aks-native-support'
                or type(data.get('version')) is not int or data['version'] != 1
                or type(data.get('compatibility')) is not dict or type(data.get('sources')) is not dict
                or type(data.get('files')) is not dict or type(data.get('library')) is not str):
            raise ValueError('invalid native support manifest')
        suffix = data['compatibility'].get('suffix')
        if type(suffix) is not str or data['library'] != '_aks_buffer_guard' + suffix:
            raise ValueError('invalid native support library name')
        if data.get('pool') != 'pool.so' or set(data['files']) != {data['library'], 'pool.so'}:
            raise ValueError('invalid native support file set')
        for name, digest in data['files'].items():
            library = self._path(name)
            if type(digest) is not str or len(digest) != 64 or file_hash(library) != digest:
                raise ValueError('native support library hash mismatch')
            elf = _elf(library)
            if any(data['compatibility'].get(k) != v for k, v in elf.items()):
                raise ValueError('native support ELF platform mismatch')
        return data

    def _load_module(self):
        from . import buffer_guard
        buffer_guard._require_runtime(self)
        data = self._validate()
        if data['compatibility'] != _compatibility():
            raise ValueError('native support Python, NumPy or platform compatibility mismatch')
        if data['sources'] != _sources():
            raise ValueError('native support binding source/ABI mismatch')
        key = ('aot-native-support', str(self._directory), self._manifest_hash)
        with buffer_guard._lock:
            module = buffer_guard._modules.get(key)
            if module is None:
                spec = importlib.util.spec_from_file_location('_aks_buffer_guard', self._path(data['library']))
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                buffer_guard._modules[key] = module
        return module


def export_native_support(destination, *, compiler):
    """Build/export bindings once, separately from all numerical AOT binaries."""
    from .buffer_guard import _load_module, _require_runtime
    from .pool import build_pool_library
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    _require_runtime(compiler)
    compatibility, sources = _compatibility(), _sources()
    module = _load_module(compiler)
    library = Path(module.__file__)
    artifact = _json(library.parent / 'artifact.json')
    digest = file_hash(library)
    if artifact.get('library_sha256') != digest:
        raise ValueError('native support build artifact changed')
    expected = dict(source=sources['native/buffer_guard.cpp'], header=sources['native/pool.h'],
                    graph_header=sources['native/graph.h'], python=compatibility['python'],
                    soabi=compatibility['soabi'], numpy=compatibility['numpy'], suffix=compatibility['suffix'])
    if any(artifact.get('metadata', {}).get(k) != v for k, v in expected.items()):
        raise ValueError('native support build metadata mismatch')
    pool = build_pool_library(compiler)
    pool_artifact = _json(pool.parent / 'artifact.json')
    pool_digest = file_hash(pool)
    expected_pool = dict(source_sha256=sources['native/omp_execution.cpp'], header_sha256=sources['native/pool.h'],
                         grid_slots_header_sha256=sources['native/grid_slots.h'],
                         graph_sequence_header_sha256=sources['native/graph_sequence.h'],
                         graph_header_sha256=sources['native/graph.h'], abi=1,
                         loop_header_sha256=sources['native/loop.h'],
                         loop_program_sha256=sources['native/loop_program.h'],
                         grid_contract_sha256=sources['native/grid_contract.h'],
                         grid_program_sha256=sources['native/grid_program.h'])
    if (pool_artifact.get('library_sha256') != pool_digest or
            any(pool_artifact.get('metadata', {}).get(k) != v for k, v in expected_pool.items())):
        raise ValueError('native support pool build metadata mismatch')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.aks-support-', dir=destination.parent) as temporary:
        root = Path(temporary) / 'support'
        root.mkdir()
        name = '_aks_buffer_guard' + compatibility['suffix']
        shutil.copyfile(library, root / name)
        shutil.copyfile(pool, root / 'pool.so')
        data = dict(format='aks-native-support', version=1, compatibility=compatibility,
                    sources=sources, library=name, pool='pool.so', files={name: digest, 'pool.so': pool_digest},
                    build=artifact, pool_build=pool_artifact)
        (root / 'native-support.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        NativeSupport(root)
        if _compatibility() != compatibility or _sources() != sources:
            raise ValueError('native support environment changed during export')
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        os.rename(root, destination)
    return destination
