"""Bounded native build reuse within one compiler-owned tuning invocation."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import re
import shutil
import threading


_ACTIVE = ContextVar('aks_artifact_reuse', default=None)
_DESCRIPTIVE = frozenset({'schedule', 'workspace_plan', 'region_plan'})


@dataclass
class _Scope:
    compiler: object
    thread: int
    values: dict = field(default_factory=dict)
    active: bool = True


def _scope(compiler):
    state = _ACTIVE.get()
    return (state if state is not None and state.active and state.compiler is compiler
            and state.thread == threading.get_ident() else None)


@contextmanager
def artifact_scope(compiler):
    from .runtime import Compiler

    if type(compiler) is not Compiler:
        yield
        return
    state = _Scope(compiler, threading.get_ident())
    token = _ACTIVE.set(state)
    try:
        yield
    finally:
        state.active = False
        state.values.clear()
        _ACTIVE.reset(token)


def _key(compiler, source, backend, metadata):
    if hashlib.sha256(source.encode()).hexdigest() != metadata.get('source_sha256'):
        return None
    # Source-location/time macros and non-system headers can depend on the
    # artifact directory. Unknown custom compilation contracts are not merged.
    if backend == 'c' and (any(m in source for m in
            ('__FILE__', '__BASE_FILE__', '__DATE__', '__TIME__', '__TIMESTAMP__'))
            or re.search(r'^\s*#\s*include\s*(?!<)[^\s]', source, re.MULTILINE)):
        return None
    return json.dumps(dict(backend=backend, toolchain=compiler.identity,
        toolchain_flags=list(compiler.toolchain.flags),
        metadata={k:v for k,v in metadata.items() if k not in _DESCRIPTIVE}),
        sort_keys=True, allow_nan=False)


def copy_artifact(compiler, source, backend, metadata, product):
    """Copy verified bytes into the caller's temporary publication directory."""
    from .runtime import file_hash

    state = _scope(compiler)
    if state is None:
        return None
    key = _key(compiler, source, backend, metadata)
    if key is None or key not in state.values:
        return None
    library, saved = state.values[key]
    try:
        current = json.loads((library.parent/'artifact.json').read_text(encoding='utf-8'))
        if current != saved or file_hash(library) != saved['library_sha256']:
            state.values.pop(key)
            return None
        shutil.copyfile(library, product)
        if file_hash(product) != saved['library_sha256']:
            state.values.pop(key)
            return None
    except (OSError, ValueError, KeyError):
        state.values.pop(key)
        return None
    return dict(command=deepcopy(saved['command']),
                commands=deepcopy(saved.get('commands', [saved['command']])),
                library_sha256=saved['library_sha256'],
                source_artifact=str(library))


def remember_artifact(compiler, source, backend, metadata, library, saved):
    state = _scope(compiler)
    if state is None:
        return
    key = _key(compiler, source, backend, metadata)
    if key is None or key in state.values:
        return
    # Keep only paths and manifest snapshots, never library bytes or loaded calls.
    if len(state.values) >= 64:
        state.values.pop(next(iter(state.values)))
    state.values[key] = (library, deepcopy(saved))
