"""Process-local worker sharing for compatible implicitly owned JIT pools."""
import os
from pathlib import Path
import platform
import threading
import weakref

from .pool import NativePool, build_pool_library, validate_cpus
from .runtime import Compiler, file_hash
from .target import Target

_roots = weakref.WeakValueDictionary()
_lock = threading.RLock()


def _after_fork():
    global _lock
    _roots.clear()
    _lock = threading.RLock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)


class _PoolLease(NativePool):
    def close(self):
        with self._condition:
            super().close()
            # Closed source handles must not keep the shared workers alive.
            self._shared_root = None


def acquire(workers, *, compiler, cpus=None):
    if type(compiler) is not Compiler or platform.system() != 'Linux':
        return NativePool(workers, compiler=compiler, **({'cpus': cpus} if cpus is not None else {}))
    cpus = validate_cpus(workers, cpus, os.sched_getaffinity(0))
    target = Target.host()
    library = Path(build_pool_library(compiler)).resolve()
    key = (str(library), file_hash(library), cpus, target)
    with _lock:
        root = _roots.get(key)
        if root is None or root._closing or not root._pointer:
            root = NativePool.__new__(NativePool)
            root.cpus, root.target = cpus, target
            root.compiler, root.library = compiler, library
            root._initialize(workers)
            _roots[key] = root
    # View creation may wait for a submission. Never hold the registry lock
    # while a user callback could need it to report a reentrant-use error.
    with root._borrow():
        lease = _PoolLease.__new__(_PoolLease)
        lease.cpus, lease.target = cpus, target
        lease.compiler, lease.library = compiler, library
        lease._initialize(workers, parent=root, independent=True)
        # The lease is the Python ownership root for its functions and views.
        # Its separate strong reference keeps native threads alive until close.
        lease._shared_root, lease._parent = root, None
    return lease
