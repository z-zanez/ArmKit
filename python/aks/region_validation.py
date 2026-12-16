"""Bounded internal region-validation reuse within one construction/compile.

Public graph imports and region traversal still construct distinct graphs.
Only immutable, already validated internal region descriptions are reused.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import os
import threading


_ACTIVE = ContextVar('aks_region_validation', default=None)
_LIMIT_BYTES = 32 << 20
_LIMIT_ENTRIES = 64


@dataclass
class _Cache:
    thread: int = field(default_factory=threading.get_ident)
    process: int = field(default_factory=os.getpid)
    values: dict = field(default_factory=dict)
    retained_bytes: int = 0
    hits: int = 0
    misses: int = 0
    active: bool = True

    def valid(self):
        return self.active and self.thread == threading.get_ident() and self.process == os.getpid()


@contextmanager
def validation_scope():
    parent = _ACTIVE.get()
    if parent is not None and parent.valid():
        yield parent
        return
    state = _Cache()
    token = _ACTIVE.set(state)
    try:
        yield state
    finally:
        state.active = False
        state.values.clear()
        state.retained_bytes = 0
        _ACTIVE.reset(token)


def scoped_validation(function):
    @wraps(function)
    def run(*args, **kwargs):
        with validation_scope():
            return function(*args, **kwargs)
    return run


def memoize(kind, keys, build):
    state = _ACTIVE.get()
    if state is None or not state.valid():
        return build()
    if callable(keys):
        keys = keys()
        if keys is None:
            return build()
    key = (kind, *keys)
    if key in state.values:
        state.hits += 1
        return state.values[key][0]
    state.misses += 1
    result = build()
    from .compilation_reuse import _retained_size
    size = _retained_size((key, result), _LIMIT_BYTES - 256)
    if size is not None:
        size += 256
        while state.values and (len(state.values) >= _LIMIT_ENTRIES or
                                state.retained_bytes + size > _LIMIT_BYTES):
            _, prior_size = state.values.pop(next(iter(state.values)))
            state.retained_bytes -= prior_size
        state.values[key] = result, size
        state.retained_bytes += size
    return result
