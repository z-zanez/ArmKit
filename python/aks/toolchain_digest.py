"""Bounded process-local compiler-binary hashes; live tool queries stay live."""
from collections import OrderedDict
import os
from pathlib import Path
import threading
import time

_LIMIT = 16
_QUIET_NS = 2_000_000_000
_entries = OrderedDict()
_lock = threading.RLock()


def _after_fork():
    global _lock
    _entries.clear()
    _lock = threading.RLock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)


def _signature(path):
    value = path.stat()
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns,
            value.st_ctime_ns, value.st_mode)


def compiler_digest(path):
    from .runtime import file_hash
    path = Path(path)
    with _lock:
        signature = _signature(path)
        key = (str(path), signature)
        # Coarse timestamp filesystems can hide an immediate same-size edit
        # whose mtime was restored. Do not trust hashes from that time window.
        settled = max(signature[3:5]) < time.time_ns() - _QUIET_NS
        cached = _entries.get(key) if settled else None
        if cached is not None:
            _entries.move_to_end(key)
            return cached
        digest = file_hash(path)
        if _signature(path) != signature:
            raise OSError('compiler file changed while computing its identity')
        if settled:
            _entries[key] = digest
            while len(_entries) > _LIMIT:
                _entries.popitem(last=False)
        return digest
