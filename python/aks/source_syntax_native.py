"""Cached CPython compiler helper for hot, live syntax checks."""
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

_modules = {}
_lock = threading.Lock()


def _after_fork():
    global _lock
    _lock = threading.Lock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)


def _load_module(compiler, includes):
    from .runtime import cache_lock, file_hash
    source = Path(__file__).parent / 'native/syntax_guard.cpp'
    suffix = sysconfig.get_config_var('EXT_SUFFIX')
    flags = ['-std=c++17', '-O3', '-shared', '-fPIC', *(f'-I{p}' for p in includes)]
    gcc = os.environ.get('AKS_GCC_ROOT')
    link = ['-lstdc++'] + ([f'-Wl,-rpath,{Path(gcc) / "lib64"}'] if gcc else [])
    metadata = dict(source_sha256=file_hash(source), toolchain=compiler.identity,
                    flags=flags, toolchain_flags=compiler.toolchain.flags,
                    link=link, python=sys.version, soabi=sysconfig.get_config_var('SOABI'), suffix=suffix)
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    directory = compiler.cache / ('syntax-guard-' + key)
    with _lock:
        module = _modules.get(str(directory))
        if module is not None:
            return module
        with cache_lock(directory):
            directory.mkdir(exist_ok=True)
            library = directory / ('_aks_syntax_guard' + suffix)
            manifest = directory / 'artifact.json'
            valid = False
            if library.is_file() and manifest.is_file():
                try:
                    saved = json.loads(manifest.read_text())
                    valid = saved['key'] == key and saved['library_sha256'] == file_hash(library)
                except (KeyError, ValueError):
                    pass
            if not valid:
                with tempfile.TemporaryDirectory(prefix='build-', dir=directory) as temporary:
                    product = Path(temporary) / library.name
                    command = [compiler.identity['compiler'], *compiler.toolchain.flags,
                               *flags, str(source), *link, '-o', str(product)]
                    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
                    (directory / 'build.log').write_text(result.stdout + result.stderr)
                    result.check_returncode()
                    saved = dict(key=key, metadata=metadata, command=command,
                                 library_sha256=file_hash(product))
                    os.replace(product, library)
                    staged = Path(temporary) / 'artifact.json'
                    staged.write_text(json.dumps(saved, indent=2))
                    os.replace(staged, manifest)
        spec = importlib.util.spec_from_file_location('_aks_syntax_guard', library)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _modules[str(directory)] = module
        return module


def make_guard(records, compiler):
    from .runtime import Compiler
    if (type(compiler) is not Compiler or platform.system() != 'Linux'
            or platform.python_implementation() != 'CPython'):
        return None
    if not isinstance(compiler.__dict__.get('cache'), Path):
        return None
    includes = tuple(dict.fromkeys((sysconfig.get_path('include'), sysconfig.get_path('platinclude'))))
    if not all(path and (Path(path) / 'Python.h').is_file() for path in includes):
        return None
    try:
        module = _load_module(compiler, includes)
    except (OSError, ImportError, subprocess.SubprocessError):
        # This helper only accelerates an existing Python correctness check.
        return None
    native = module.make_guard(tuple(records))

    def matches(root):
        return native(root)

    return matches
